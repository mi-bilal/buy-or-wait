"""Terminal entry point for public-sample evaluation and bounded experiments."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from buy_or_wait.errors import EvidenceError  # noqa: E402
from buy_or_wait.evidence import extract_evidence  # noqa: E402
from buy_or_wait.evidence_types import EvidenceResult  # noqa: E402
from buy_or_wait.groq_client import GroqError, GroqGateway  # noqa: E402
from buy_or_wait.loaders import load_dataset, load_sample_outputs  # noqa: E402
from buy_or_wait.models import DatasetBundle, Request  # noqa: E402
from buy_or_wait.recurrence import AMOUNT_POLICIES  # noqa: E402
from evaluation.evaluator import (  # noqa: E402
    EvaluationReport,
    calibrate_samples,
    rolling_backtest,
    run_samples,
    score_predictions,
    write_report,
)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False,
                  help="Public labels are used only by this evaluation harness.")
console = Console()


@app.callback()
def configure_environment() -> None:
    """Match the main CLI's private environment setup without displaying values."""
    load_dotenv(Path.cwd() / ".env", override=False)
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _mode(mode: str) -> Literal["offline", "online"]:
    if mode not in {"auto", "offline", "online"}:
        raise typer.BadParameter("mode must be auto, offline, or online")
    return "online" if mode == "online" or mode == "auto" and os.environ.get("GROQ_API_KEY", "").strip() else "offline"


def _manifest_details(manifest: Path) -> tuple[Path, str | None]:
    """Resolve an evidence or run manifest while checking its declared lineage."""
    from buy_or_wait.loaders import sha256_file
    from buy_or_wait.packaging import policy_hash
    from buy_or_wait.pipeline import RunManifest, code_hash

    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("manifest must be an object")
        if raw.get("version") != "run-v1":
            return manifest, None
        run = RunManifest.model_validate_json(json.dumps(raw))
    except (OSError, ValueError) as error:
        raise EvidenceError("Cannot read the named evaluation manifest") from error
    evidence_path = Path(run.evidence_manifest_path)
    if not evidence_path.is_absolute():
        evidence_path = manifest.resolve().parent / evidence_path
    if not evidence_path.is_file() or sha256_file(evidence_path) != run.evidence_manifest_sha256:
        raise EvidenceError("Run manifest evidence hash does not match its frozen evidence")
    if run.policy_hash != policy_hash(run.policy) or run.code_hash != code_hash():
        raise EvidenceError("Run manifest policy or implementation fingerprint is stale")
    return evidence_path, run.policy


def _evidence(bundle: DatasetBundle, mode: str, cache_dir: Path, manifest: Path | None = None) -> EvidenceResult:
    if manifest is not None:
        from buy_or_wait.pipeline import load_evidence

        evidence_path, _ = _manifest_details(manifest)
        return load_evidence(evidence_path, bundle, bundle.sample_requests)
    return extract_evidence(bundle, bundle.sample_requests, mode=_mode(mode), cache_dir=cache_dir)


def _selected_policy(policy: str | None, manifest: Path | None) -> str:
    run_policy = _manifest_details(manifest)[1] if manifest else None
    if policy is not None and run_policy is not None and policy != run_policy:
        raise EvidenceError("Requested evaluation policy differs from the named run manifest")
    selected = policy or run_policy or "mean_last_3"
    if selected not in AMOUNT_POLICIES:
        raise typer.BadParameter(f"policy must be one of: {', '.join(AMOUNT_POLICIES)}")
    return selected


def _display(report: EvaluationReport, output: Path) -> None:
    table = Table(title=f"Public samples: {report.count}; degraded={report.degraded}")
    table.add_column("Metric")
    table.add_column("Result", justify="right")
    for field, count in report.exact_counts.items():
        table.add_row(field, f"{count}/{report.count}")
    table.add_row("Decision fields exact", f"{report.decision_exact_count}/{report.count}")
    table.add_row("Amount MAE", str(report.amount.mae))
    table.add_row("Independent validation errors", str(len(report.validation_errors)))
    console.print(table)
    console.print(f"Report: {output.resolve()}")


@app.command()
def samples(
    dataset_dir: Path = Path("dataset"),
    output: Path = Path("reports/samples.json"),
    mode: str = "auto",
    policy: str | None = None,
    cache_dir: Path = Path(".cache/buy_or_wait/evaluation"),
    manifest: Annotated[Path | None, typer.Option(help="Frozen evidence/run manifest; performs no model calls")] = None,
) -> None:
    """Score every public sample and independently validate its financial plan."""
    bundle = load_dataset(dataset_dir)
    selected_policy = _selected_policy(policy, manifest)
    report, _ = run_samples(bundle, _evidence(bundle, mode, cache_dir, manifest), selected_policy)
    write_report(report, output)
    _display(report, output)
    if report.validation_errors:
        raise typer.Exit(6)


@app.command()
def backtest(
    dataset_dir: Path = Path("dataset"),
    output: Path = Path("reports/backtest.json"),
    samples_only: bool = False,
    origins_per_user: Annotated[int, typer.Option(min=1, max=12)] = 4,
) -> None:
    """Refit recurrence on historical prefixes without labels or future evidence."""
    bundle = load_dataset(dataset_dir)
    report = rolling_backtest(bundle, samples_only=samples_only, origins_per_user=origins_per_user)
    write_report(report, output)
    console.print(f"Historical origins: {report['origins']}; report: {output.resolve()}")


@app.command()
def calibrate(
    dataset_dir: Path = Path("dataset"),
    output: Path = Path("reports/calibration.json"),
    mode: str = "auto",
    folds: Annotated[int, typer.Option(min=2, max=10)] = 5,
    cache_dir: Path = Path(".cache/buy_or_wait/evaluation"),
    manifest: Annotated[Path | None, typer.Option(help="Frozen evidence/run manifest; performs no model calls")] = None,
) -> None:
    """Choose a global recurrence policy with honest out-of-fold metrics."""
    bundle = load_dataset(dataset_dir)
    report = calibrate_samples(bundle, _evidence(bundle, mode, cache_dir, manifest), folds)
    write_report(report, output)
    console.print(f"Selected policy: {report['selected_policy']}; hash: {report['policy_sha256']}")
    console.print(f"Report: {output.resolve()}")


def _subset_requests(requests: Sequence[Request], count: int) -> tuple[Request, ...]:
    return tuple(sorted(requests, key=lambda request: hashlib.sha256(request.request_id.encode()).hexdigest())[:count])


@app.command("compare-models")
def compare_models(
    dataset_dir: Path = Path("dataset"),
    output: Path = Path("reports/model_comparison.json"),
    model: Annotated[list[str] | None, typer.Option("--model")] = None,
    max_requests: Annotated[int, typer.Option(min=1, max=25)] = 4,
    max_calls: Annotated[int, typer.Option(min=1, max=200)] = 20,
    cache_dir: Path = Path(".cache/buy_or_wait/comparison"),
) -> None:
    """Compare real Groq extractions on one fixed subset under experiment limits."""
    if not os.environ.get("GROQ_API_KEY", "").strip():
        write_report({"status": "skipped", "reason": "GROQ_API_KEY is not configured; no model calls or model scores were fabricated."}, output)
        console.print(f"Model comparison skipped: no GROQ_API_KEY. Report: {output.resolve()}")
        return
    from buy_or_wait.engine import analyze_request

    bundle = load_dataset(dataset_dir)
    selected_requests = _subset_requests(bundle.sample_requests, max_requests)
    truth = load_sample_outputs(bundle.path)
    chosen_users = {request.user_id for request in selected_requests}
    gateway = GroqGateway(experimental=True, max_wall_seconds=600, experimental_call_budget=max_calls)
    results: dict[str, Any] = {}
    try:
        capabilities = gateway.probe(vision=any(image.user_id in chosen_users for image in bundle.images))
        available = tuple(str(name) for name in capabilities.get("text_models", ()))
        selected_models = tuple(model or available)
        for model_id in selected_models:
            if model_id not in available:
                results[model_id] = {"status": "unavailable", "reason": "Model did not pass the account capability probe."}
                continue
            if len(gateway.usage) >= max_calls:
                results[model_id] = {"status": "skipped", "reason": "Experimental call budget exhausted."}
                continue
            # One gateway shares the experiment quota across all comparisons.
            gateway.capabilities = {**capabilities, "text_models": list(available),
                                    "vision_models": list(capabilities.get("vision_models", ()))}
            before = {record.call_id for record in gateway.usage}
            try:
                evidence = extract_evidence(bundle, selected_requests, mode="online", cache_dir=cache_dir,
                                            client=gateway, text_model=model_id)
                predictions = [analyze_request(bundle, request, evidence).output for request in selected_requests]
                report = score_predictions([truth[request.request_id] for request in selected_requests], predictions,
                                           {request.request_id: request.requested_amount for request in selected_requests},
                                           degraded=evidence.degraded)
                calls = [record for record in gateway.usage if record.call_id not in before]
                results[model_id] = {"status": "completed", "metrics": report.to_dict(), "actual_calls": len(calls),
                                     "input_tokens": sum(record.input_tokens for record in calls),
                                     "output_tokens": sum(record.output_tokens for record in calls),
                                     "cached_tokens": sum(record.cached_tokens for record in calls),
                                     "estimated_cost_usd": sum((record.estimated_cost_usd for record in calls), Decimal("0")),
                                     "latency_ms": sum(record.latency_ms for record in calls),
                                     "cache_hits": evidence.cache_hits,
                                     "unresolved_amounts": len(evidence.unresolved_event_ids)}
            except GroqError as error:
                results[model_id] = {"status": "failed", "reason": str(error)}
    except GroqError as error:
        results["capability_probe"] = {"status": "failed", "reason": str(error)}
    finally:
        gateway.close()
    write_report({"models": results, "request_ids": [request.request_id for request in selected_requests],
                  "actual_calls_including_probe": len(gateway.usage), "requested_max_calls": max_calls,
                  "policy": "Experimental gateway caps each model at 20% of conservative daily request/token limits; actual account headers may lower usable quota.",
                  "limitation": "Tiny public subset comparison is diagnostic; it is not a statistically decisive model ranking."}, output)
    console.print(f"Model comparison report: {output.resolve()}")


@app.command()
def ablations(
    dataset_dir: Path = Path("dataset"),
    output: Path = Path("reports/ablations.json"),
    mode: str = "offline",
    cache_dir: Path = Path(".cache/buy_or_wait/evaluation"),
    manifest: Annotated[Path | None, typer.Option(help="Frozen evidence/run manifest; performs no model calls")] = None,
    policy: str | None = None,
) -> None:
    """Measure structured-only, deterministic-message, and available multimodal evidence."""
    bundle = load_dataset(dataset_dir)
    selected_policy = _selected_policy(policy, manifest)
    offline = _evidence(bundle, "offline", cache_dir)
    variants: dict[str, EvidenceResult] = {
        "structured_only": offline.model_copy(update={"facts": ()}),
        "deterministic_messages": offline,
    }
    if manifest is not None or _mode(mode) == "online":
        full = _evidence(bundle, mode, cache_dir, manifest)
        variants["full_evidence"] = full
        variants["vision_without_messages"] = full.model_copy(update={"facts": ()})
        variants["llm_messages_without_vision"] = offline.model_copy(update={"facts": full.facts})
    results = {name: run_samples(bundle, evidence, selected_policy)[0].to_dict() for name, evidence in variants.items()}
    write_report({"ablations": results, "policy": selected_policy,
                  "notes": ["Unresolved media is never replaced by zero; affected offline modes remain degraded.",
                            "Use calibrate for recurrence-estimator comparison. Explanation generation stays deterministic."]}, output)
    console.print(f"Ablation report: {output.resolve()}")


if __name__ == "__main__":
    app()
