"""Leakage-conscious public-sample scoring and recurrence experiments.

Only this evaluation package reads sample output labels. Reports deliberately
distinguish exact prose matching, numerical equivalence, and decision accuracy.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from buy_or_wait.evidence_types import EvidenceResult
from buy_or_wait.finance_types import DecisionTrace
from buy_or_wait.models import OUTPUT_COLUMNS, DatasetBundle, FinancialEvent, OutputRow
from buy_or_wait.recurrence import (
    AMOUNT_POLICIES,
    infer_series,
    normalize_description,
    occurrence_dates,
)

ZERO = Decimal("0")
DECISION_FIELDS = tuple(field for field in OUTPUT_COLUMNS if field not in {"request_id", "decision_explanation"})
CATEGORICAL_FIELDS = ("affordability_status", "recommended_payment_method", "payment_plan", "spending_changes_needed")


class EvaluationError(ValueError):
    """Evaluation input cannot be compared without silently dropping records."""


def _ratio(numerator: int | Decimal, denominator: int) -> Decimal:
    return Decimal(numerator) / Decimal(denominator) if denominator else ZERO


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, ZERO) / len(values) if values else ZERO


def _percentile(values: Sequence[Decimal], percentile: int) -> Decimal:
    if not values:
        return ZERO
    ordered = sorted(values)
    index = max(0, (percentile * len(ordered) + 99) // 100 - 1)
    return ordered[index]


def _median(values: Sequence[Decimal]) -> Decimal:
    if not values:
        return ZERO
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _plan_semantics(value: str) -> tuple[tuple[date, Decimal], ...]:
    if value == "none":
        return ()
    result = []
    for component in value.split("|"):
        day, amount = component.split(":", 1)
        result.append((date.fromisoformat(day), Decimal(amount)))
    return tuple(result)


@dataclass(frozen=True)
class AmountMetrics:
    exact_count: int
    exact_rate: Decimal
    mae: Decimal
    median_absolute_error: Decimal
    p90_absolute_error: Decimal
    mean_normalized_error: Decimal


@dataclass(frozen=True)
class EvaluationReport:
    count: int
    full_row_exact_count: int
    full_row_exact_rate: Decimal
    decision_exact_count: int
    decision_exact_rate: Decimal
    exact_counts: dict[str, int]
    exact_rates: dict[str, Decimal]
    semantic_plan_match_count: int
    amount: AmountMetrics
    mismatches: tuple[dict[str, Any], ...]
    slices: dict[str, dict[str, Any]]
    degraded: bool = False
    validation_errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _index(rows: Sequence[OutputRow]) -> dict[str, OutputRow]:
    result: dict[str, OutputRow] = {}
    for row in rows:
        if row.request_id in result:
            raise EvaluationError(f"Duplicate prediction or label: {row.request_id}")
        result[row.request_id] = row
    return result


def score_predictions(
    expected: Sequence[OutputRow],
    actual: Sequence[OutputRow],
    requested_amounts: Mapping[str, Decimal] | None = None,
    metadata: Mapping[str, Mapping[str, str]] | None = None,
    *,
    degraded: bool = False,
    validation_errors: Sequence[str] = (),
) -> EvaluationReport:
    truth = _index(expected)
    predictions = _index(actual)
    if truth.keys() != predictions.keys():
        raise EvaluationError(f"Prediction IDs differ: missing={sorted(truth.keys() - predictions.keys())}, unexpected={sorted(predictions.keys() - truth.keys())}")
    counts: Counter[str] = Counter()
    full_exact = decision_exact = semantic_plan = 0
    errors: list[Decimal] = []
    normalized: list[Decimal] = []
    mismatches: list[dict[str, Any]] = []
    slice_rows: dict[str, list[str]] = defaultdict(list)
    for request_id, target in truth.items():
        prediction = predictions[request_id]
        target_values, actual_values = target.csv_dict(), prediction.csv_dict()
        matches = {field: target_values[field] == actual_values[field] for field in OUTPUT_COLUMNS[1:]}
        for field, matched in matches.items():
            counts[field] += matched
        full_exact += all(matches.values())
        decision_exact += all(matches[field] for field in DECISION_FIELDS)
        semantic_plan += _plan_semantics(target.payment_plan) == _plan_semantics(prediction.payment_plan)
        error = abs(target.amount_safe_to_pay - prediction.amount_safe_to_pay)
        errors.append(error)
        denominator = (requested_amounts or {}).get(request_id, max(target.amount_safe_to_pay, Decimal("1")))
        if denominator <= 0:
            raise EvaluationError("Requested amounts must be positive for normalized errors")
        normalized.append(error / denominator)
        changed = {field: {"expected": target_values[field], "actual": actual_values[field]}
                   for field, matched in matches.items() if not matched}
        if changed:
            mismatches.append({"request_id": request_id, "fields": changed, "absolute_amount_error": error})
        for key, value in (metadata or {}).get(request_id, {}).items():
            slice_rows[f"{key}={value}"].append(request_id)
    count = len(truth)
    slices: dict[str, dict[str, Any]] = {}
    for label, ids in sorted(slice_rows.items()):
        subset = score_predictions([truth[key] for key in ids], [predictions[key] for key in ids], requested_amounts)
        slices[label] = {"count": subset.count, "decision_exact_rate": subset.decision_exact_rate,
                         "exact_rates": subset.exact_rates, "amount_mae": subset.amount.mae,
                         "normalized_error": subset.amount.mean_normalized_error}
    exact_counts = {field: counts[field] for field in OUTPUT_COLUMNS[1:]}
    return EvaluationReport(
        count, full_exact, _ratio(full_exact, count), decision_exact, _ratio(decision_exact, count),
        exact_counts, {field: _ratio(value, count) for field, value in exact_counts.items()}, semantic_plan,
        AmountMetrics(sum(error == 0 for error in errors), _ratio(sum(error == 0 for error in errors), count),
                      _mean(errors), _median(errors), _percentile(errors, 90), _mean(normalized)),
        tuple(mismatches), slices, degraded, tuple(validation_errors),
    )


def sample_metadata(bundle: DatasetBundle, rows: Sequence[OutputRow], evidence: EvidenceResult | None = None) -> dict[str, dict[str, str]]:
    truth = _index(rows)
    message_users = {message.user_id for message in bundle.messages}
    image_users = {image.user_id for image in bundle.images}
    linked_users = {event.user_id for event in bundle.events if event.linked_event_id}
    messages_by_user: dict[str, list[str]] = defaultdict(list)
    for message in bundle.messages:
        messages_by_user[message.user_id].append(message.message_text.casefold())
    result: dict[str, dict[str, str]] = {}
    for request in bundle.sample_requests:
        messages = " ".join(messages_by_user[request.user_id])
        language = "id" if any(token in messages for token in (" gaji ", " belum ", " sudah ", " pembayaran ")) else ("en" if messages else "none")
        user_facts = [fact for fact in (evidence.facts if evidence else ()) if fact.user_id == request.user_id]
        families = sorted({f"{fact.action}:{fact.category or 'unspecified'}" for fact in user_facts})
        series = infer_series([event for event in bundle.events if event.user_id == request.user_id], request.request_date,
                              evidence.resolved_amounts if evidence else {})
        result[request.request_id] = {
            "request_type": str(request.request_type), "currency": str(bundle.profiles[request.user_id].home_currency),
            "outcome": truth[request.request_id].affordability_status,
            "payment_method": truth[request.request_id].recommended_payment_method,
            "image": str(request.user_id in image_users).lower(),
            "message": str(request.user_id in message_users).lower(), "language": language,
            "lifecycle": str(request.user_id in linked_users).lower(),
            "message_family": "+".join(families) or "none",
            "recurrence_archetype": "+".join(sorted({item.kind for item in series})) or "none",
        }
    return result


def run_samples(bundle: DatasetBundle, evidence: EvidenceResult, policy: str = "mean_last_3") -> tuple[EvaluationReport, tuple[DecisionTrace, ...]]:
    from buy_or_wait.engine import analyze_request
    from buy_or_wait.loaders import load_sample_outputs
    from buy_or_wait.validation import validate_decision

    expected_by_id = load_sample_outputs(bundle.path)
    expected = tuple(expected_by_id[request.request_id] for request in bundle.sample_requests)
    traces = tuple(analyze_request(bundle, request, evidence, policy=policy) for request in bundle.sample_requests)
    errors: list[str] = []
    for request, trace in zip(bundle.sample_requests, traces, strict=True):
        validation = validate_decision(bundle, request, evidence, trace.output, policy=policy)
        errors.extend(f"{request.request_id}: {error}" for error in validation.errors)
    report = score_predictions(expected, [trace.output for trace in traces],
                               {request.request_id: request.requested_amount for request in bundle.sample_requests},
                               sample_metadata(bundle, expected, evidence), degraded=evidence.degraded,
                               validation_errors=errors)
    return report, traces


def stratified_folds(metadata: Mapping[str, Mapping[str, str]], folds: int = 5) -> tuple[tuple[str, ...], ...]:
    """Deterministic approximate multilabel balancing for tiny, sparse samples.

    Exact stratification across every intersection is impossible for rare labels;
    Greedy marginal balancing preserves whole requests. Repeated-user datasets
    need group-aware folds; the supplied public corpus has one request per user.
    """
    if not 2 <= folds <= len(metadata):
        raise EvaluationError("Cross-validation needs 2 <= folds <= sample count")
    strata = {key: tuple(f"{name}={value}" for name, value in sorted(values.items())) for key, values in metadata.items()}
    frequency = Counter(value for values in strata.values() for value in values)
    ordered = sorted(metadata, key=lambda key: (
        -sum((Decimal(1) / frequency[value] for value in strata[key]), ZERO),
        hashlib.sha256(key.encode()).hexdigest(),
    ))
    allocated: list[list[str]] = [[] for _ in range(folds)]
    seen: list[Counter[str]] = [Counter() for _ in range(folds)]
    target_size = (len(metadata) + folds - 1) // folds
    for key in ordered:
        index = min(range(folds), key=lambda item: (
            len(allocated[item]) >= target_size,
            sum((Decimal(seen[item][value]) / frequency[value] for value in strata[key]), ZERO),
            len(allocated[item]), item,
        ))
        allocated[index].append(key)
        seen[index].update(strata[key])
    return tuple(tuple(sorted(group)) for group in allocated)


def _quality_key(report: EvaluationReport, policy: str) -> tuple[Any, ...]:
    categorical = sum(report.exact_counts[field] for field in CATEGORICAL_FIELDS)
    return (bool(report.validation_errors), -categorical,
            -report.exact_counts["earliest_date_for_full_payment"], report.amount.mean_normalized_error,
            policy != "mean_last_3", AMOUNT_POLICIES.index(policy))


def select_policy(reports: Mapping[str, EvaluationReport], baseline: str = "mean_last_3") -> str:
    if baseline not in reports:
        raise EvaluationError("Calibration baseline is missing")
    baseline_report = reports[baseline]
    valid_policies = [policy for policy, report in reports.items() if not report.validation_errors]
    if not valid_policies:
        raise EvaluationError("No recurrence policy passes independent contract validation")
    if baseline_report.validation_errors:
        return min(valid_policies, key=lambda policy: _quality_key(reports[policy], policy))
    eligible = [baseline]
    for policy, report in reports.items():
        if policy == baseline or report.validation_errors:
            continue
        baseline_counts = [baseline_report.exact_counts[field] for field in CATEGORICAL_FIELDS]
        candidate_counts = [report.exact_counts[field] for field in CATEGORICAL_FIELDS]
        no_regression = all(new >= old for new, old in zip(candidate_counts, baseline_counts, strict=True))
        categorical_improvement = no_regression and any(new > old for new, old in zip(candidate_counts, baseline_counts, strict=True))
        amount_improvement = report.amount.mean_normalized_error <= baseline_report.amount.mean_normalized_error * Decimal("0.95") and report.amount.mean_normalized_error < baseline_report.amount.mean_normalized_error
        date_no_regression = report.exact_counts["earliest_date_for_full_payment"] >= baseline_report.exact_counts["earliest_date_for_full_payment"]
        if no_regression and (categorical_improvement or amount_improvement and date_no_regression):
            eligible.append(policy)
    return min(eligible, key=lambda policy: _quality_key(reports[policy], policy))


def calibrate_samples(bundle: DatasetBundle, evidence: EvidenceResult, folds: int = 5) -> dict[str, Any]:
    from buy_or_wait.engine import analyze_request
    from buy_or_wait.loaders import load_sample_outputs
    from buy_or_wait.validation import validate_decision

    truth = load_sample_outputs(bundle.path)
    requests = {request.request_id: request for request in bundle.sample_requests}
    truth = {key: truth[key] for key in requests}
    amounts = {key: request.requested_amount for key, request in requests.items()}
    metadata = sample_metadata(bundle, tuple(truth.values()), evidence)
    assignments = stratified_folds(metadata, folds)
    predictions: dict[str, dict[str, OutputRow]] = {}
    errors_by_policy: dict[str, dict[str, tuple[str, ...]]] = {}
    for policy in AMOUNT_POLICIES:
        predictions[policy] = {}
        errors_by_policy[policy] = {}
        for key, request in requests.items():
            prediction = analyze_request(bundle, request, evidence, policy=policy).output
            predictions[policy][key] = prediction
            errors_by_policy[policy][key] = validate_decision(bundle, request, evidence, prediction, policy=policy).errors
    oof: dict[str, OutputRow] = {}
    oof_errors: list[str] = []
    fold_reports: list[dict[str, Any]] = []
    for number, heldout in enumerate(assignments):
        training = sorted(requests.keys() - set(heldout))
        training_reports = {policy: score_predictions([truth[key] for key in training], [outputs[key] for key in training], amounts,
                                                       degraded=evidence.degraded,
                                                       validation_errors=[error for key in training for error in errors_by_policy[policy][key]])
                            for policy, outputs in predictions.items()}
        selected = select_policy(training_reports)
        for key in heldout:
            oof[key] = predictions[selected][key]
            oof_errors.extend(errors_by_policy[selected][key])
        heldout_report = score_predictions([truth[key] for key in heldout], [oof[key] for key in heldout], amounts,
                                           degraded=evidence.degraded,
                                           validation_errors=[error for key in heldout for error in errors_by_policy[selected][key]])
        fold_reports.append({"fold": number, "training_count": len(training), "heldout_request_ids": heldout,
                             "selected_policy": selected, "heldout_metrics": heldout_report.to_dict()})
    reports = {policy: score_predictions(tuple(truth.values()), tuple(outputs.values()), amounts,
                                         degraded=evidence.degraded,
                                         validation_errors=[error for errors in errors_by_policy[policy].values() for error in errors])
               for policy, outputs in predictions.items()}
    selected = select_policy(reports)
    policy_config = {"version": "global-policy-v1", "monthly": "last", "short_cadence": selected}
    policy_hash = hashlib.sha256(json.dumps(policy_config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"selected_policy": selected, "policy_table": policy_config, "policy_sha256": policy_hash,
            "folds": fold_reports, "out_of_fold": score_predictions(tuple(truth.values()), tuple(oof.values()), amounts, metadata,
                                                                       degraded=evidence.degraded, validation_errors=oof_errors).to_dict(),
            "all_sample_policy_metrics": {policy: report.to_dict() for policy, report in reports.items()},
            "limitations": ["Final policy uses all public samples; only out-of-fold metrics estimate generalization.",
                            "Rare strata cannot all occur in every fold; marginal strata are balanced approximately.",
                            "Twenty-five public examples have high statistical uncertainty; contract checks take precedence."]}


def _next_actual(events: Sequence[FinancialEvent], cutoff: date, category: str, currency: str,
                 flexibility: str, description: str | None, resolved: Mapping[str, Decimal]) -> tuple[date, Decimal] | None:
    candidates = sorted((event for event in events if event.status == "settled" and event.settlement_date is not None
                         and event.settlement_date > cutoff and event.category == category
                         and str(event.currency) == currency and str(event.flexibility) == flexibility
                         and (description is None or normalize_description(event.description) == description)),
                        key=lambda event: (event.settlement_date or date.max, event.event_id))
    for event in candidates:
        amount = resolved.get(event.event_id, event.amount)
        if amount is not None and event.settlement_date is not None:
            return event.settlement_date, amount
    return None


def rolling_backtest(bundle: DatasetBundle, evidence: EvidenceResult | None = None,
                     *, samples_only: bool = False, origins_per_user: int = 4) -> dict[str, Any]:
    if origins_per_user < 1:
        raise EvaluationError("origins_per_user must be positive")
    resolved = evidence.resolved_amounts if evidence else {}
    requests = bundle.sample_requests if samples_only else bundle.all_requests
    events_by_user: dict[str, list[FinancialEvent]] = defaultdict(list)
    for event in bundle.events:
        events_by_user[event.user_id].append(event)
    errors: dict[tuple[str, str], list[tuple[Decimal, Decimal, int]]] = defaultdict(list)
    unmatched = 0
    origin_count = 0
    for request in requests:
        history = [event for event in events_by_user[request.user_id] if event.status == "settled" and
                   event.settlement_date is not None and event.settlement_date <= request.request_date]
        dates = sorted({event.settlement_date for event in history if event.settlement_date is not None})
        if len(dates) < 12:
            continue
        eligible = [day for day in dates if dates[0] + timedelta(days=90) <= day <= dates[-1] - timedelta(days=7)]
        if not eligible:
            continue
        origins = sorted({eligible[min(len(eligible) - 1, (index + 1) * len(eligible) // (origins_per_user + 1))]
                          for index in range(origins_per_user)})
        for cutoff in origins:
            origin_count += 1
            prefix = [event for event in history if event.settlement_date is not None and event.settlement_date <= cutoff]
            for policy in AMOUNT_POLICIES:
                for series in infer_series(prefix, cutoff, resolved, policy=policy):
                    target = _next_actual(history, cutoff, series.category, series.currency, series.flexibility,
                                          normalize_description(series.description) if series.kind == "monthly" else None, resolved)
                    projected = occurrence_dates(series, cutoff + timedelta(days=1), cutoff + timedelta(days=35))
                    if target is None or not projected:
                        unmatched += 1
                        continue
                    actual_day, actual_amount = target
                    error = abs(series.amount - actual_amount)
                    errors[(policy, series.kind)].append((error, error / max(actual_amount, Decimal("0.01")), abs((projected[0] - actual_day).days)))
    results = {}
    for (policy, archetype), observations in sorted(errors.items()):
        results[f"{policy}:{archetype}"] = {
            "count": len(observations), "amount_mae": _mean([row[0] for row in observations]),
            "normalized_amount_error": _mean([row[1] for row in observations]),
            "date_mae_days": _mean([Decimal(row[2]) for row in observations]),
            "exact_date_rate": _ratio(sum(row[2] == 0 for row in observations), len(observations)),
        }
    return {"origins": origin_count, "unmatched_series_policy_observations": unmatched, "results": results,
            "method": "Recurrence is refit separately at each historical prefix; future messages and future event rows are withheld.",
            "limitation": "Next matching settled event is the observational target; unknown missing events cannot be scored."}


def write_report(report: Mapping[str, Any] | EvaluationReport, output: Path) -> Path:
    value = report.to_dict() if isinstance(report, EvaluationReport) else dict(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, default=str, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = output.with_suffix(".md")
    rows = value.get("exact_counts")
    if isinstance(rows, dict):
        lines = ["# Public sample evaluation", "", f"Requests: {value['count']}. Degraded evidence: {value.get('degraded', False)}.", "",
                 "Exact prose matching is reported separately from decision fields. No score below is a hidden-test claim.", "",
                 "| Field | Exact matches |", "| --- | ---: |"]
        lines.extend(f"| {field} | {count} / {value['count']} |" for field, count in rows.items())
        lines.extend(["", f"Full-row exact: {value['full_row_exact_count']}; decision-field exact: {value['decision_exact_count']}.",
                      "", "Detailed numerical errors, mismatches, and slices are in the adjacent JSON report.", ""])
    else:
        lines = ["# Evaluation experiment", "", "Machine-readable results are in the adjacent JSON report.", "",
                 "```json", json.dumps(value, default=str, indent=2, ensure_ascii=False), "```", ""]
    markdown.write_text("\n".join(lines), encoding="utf-8")
    return output
