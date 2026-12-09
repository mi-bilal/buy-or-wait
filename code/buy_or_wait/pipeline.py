"""Fixed LangGraph workflow, frozen evidence, deterministic replay and atomic output."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from .engine import analyze_request
from .errors import EvidenceError, InvariantError
from .evidence import extract_evidence
from .evidence_types import EvidenceManifest, EvidenceResult, UsageRecord
from .finance_types import DecisionTrace
from .groq_client import PRICES, PRICING_DATE, digest
from .loaders import load_dataset, load_output, sha256_file
from .models import OUTPUT_COLUMNS, DatasetBundle, FrozenModel, OutputRow, Request
from .observability import RecordingTelemetry
from .validation import validate_output_rows


class RunManifest(FrozenModel):
    version: str = "run-v1"
    run_id: str
    created_at: datetime
    mode: str
    strict_submission: bool
    degraded: bool
    unresolved_event_ids: tuple[str, ...]
    request_count: int
    output_path: str
    output_sha256: str
    evidence_manifest_path: str
    evidence_manifest_sha256: str
    usage_report_sha256: str
    validation_passed: bool
    replay_verified: bool
    policy: str
    policy_hash: str
    code_hash: str
    dataset_hashes: dict[str, str]
    duration_ms: int
    usage: tuple[UsageRecord, ...]
    warnings: tuple[str, ...]
    manifest_path: str
    usage_report_path: str = ""
    invocation_call_ids: tuple[str, ...] = ()
    reused_call_ids: tuple[str, ...] = ()


class PipelineState(TypedDict, total=False):
    run_id: str
    dataset_dir: str
    output_path: str
    cache_dir: str
    mode: str
    strict_submission: bool
    samples: bool
    policy: str
    evidence_manifest_path: str
    traces_path: str
    request_count: int
    degraded: bool
    output_sha256: str
    validation_passed: bool
    replay_verified: bool
    manifest_path: str
    code_hash: str
    dataset_fingerprint: str
    invocation_call_ids: list[str]


class StateBoundary(FrozenModel):
    run_id: str
    dataset_dir: str
    output_path: str
    cache_dir: str
    mode: Literal["auto", "online", "offline", "replay"]
    strict_submission: bool
    samples: bool
    policy: str
    evidence_manifest_path: str = ""
    traces_path: str = ""
    request_count: int = 0
    degraded: bool = False
    output_sha256: str = ""
    validation_passed: bool = False
    replay_verified: bool = False
    manifest_path: str = ""
    code_hash: str = ""
    dataset_fingerprint: str = ""
    invocation_call_ids: list[str] = Field(default_factory=list)


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, default=str) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8", newline="\n")
    temporary.replace(path)


def csv_bytes(rows: tuple[OutputRow, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(row.csv_dict() for row in rows)
    return stream.getvalue().encode("utf-8")


def code_hash() -> str:
    from .packaging import source_code_hash
    return source_code_hash(Path(__file__).resolve().parent.parent)


def extraction_fingerprint() -> str:
    base = Path(__file__).resolve().parent
    return digest({name: sha256_file(base / name) for name in (
        "evidence.py", "evidence_types.py", "groq_client.py", "prompts.py", "image_arithmetic.py",
        "models.py", "loaders.py", "telemetry.py",
    )})


def save_evidence(bundle: DatasetBundle, evidence: EvidenceResult, requests: tuple[Request, ...], directory: Path,
                  expected_fingerprint: str | None = None) -> Path:
    fingerprint = extraction_fingerprint()
    if expected_fingerprint is not None and expected_fingerprint != fingerprint:
        raise EvidenceError("Extraction implementation changed during the run; cached work is retained for a clean retry")
    manifest = EvidenceManifest(
        created_at=datetime.now(UTC), request_ids=tuple(r.request_id for r in requests),
        dataset_hashes=bundle.hashes, evidence=evidence,
        evidence_sha256=digest(evidence.model_dump(mode="json")),
        extraction_fingerprint=fingerprint,
    )
    path = directory / f"{manifest.evidence_sha256}.json"
    if not path.exists():
        _json_write(path, manifest.model_dump(mode="json"))
    return path


def load_evidence(path: Path, bundle: DatasetBundle, requests: tuple[Request, ...]) -> EvidenceResult:
    try:
        manifest = EvidenceManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvidenceError("Missing or invalid evidence manifest") from exc
    if manifest.dataset_hashes != bundle.hashes or manifest.evidence.source_hashes != bundle.hashes:
        raise EvidenceError("Evidence manifest is stale: dataset/media hashes changed")
    if not set(r.request_id for r in requests) <= set(manifest.request_ids):
        raise EvidenceError("Evidence manifest does not cover the requested rows")
    if digest(manifest.evidence.model_dump(mode="json")) != manifest.evidence_sha256:
        raise EvidenceError("Evidence manifest content hash mismatch")
    if manifest.extraction_fingerprint != extraction_fingerprint():
        raise EvidenceError("Evidence manifest extraction prompts, schemas or configuration changed")
    from .prompts import PROMPT_VERSION
    if manifest.evidence.prompt_version != PROMPT_VERSION:
        raise EvidenceError("Evidence manifest prompt version is stale")
    return manifest.evidence


def _matching_manifest(directory: Path, bundle: DatasetBundle, requests: tuple[Request, ...], strict: bool) -> Path | None:
    for path in sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            evidence = load_evidence(path, bundle, requests)
            if not strict or not evidence.degraded:
                return path
        except EvidenceError:
            continue
    return None


def write_usage_report(path: Path, run: RunManifest) -> None:
    """Report observed calls exactly; reused extraction calls retain original provenance."""
    grouped: dict[str, list[UsageRecord]] = defaultdict(list)
    for record in run.usage:
        grouped[record.model].append(record)
    total_in = sum(record.input_tokens for record in run.usage)
    total_out = sum(record.output_tokens for record in run.usage)
    total_cached = sum(record.cached_tokens for record in run.usage)
    total_cost = sum((record.estimated_cost_usd for record in run.usage), Decimal(0))
    divisor = Decimal(run.request_count or 1)
    invoked_ids = set(run.invocation_call_ids)
    invocation = tuple(record for record in run.usage if record.call_id in invoked_ids)
    invoked_input = sum(record.input_tokens for record in invocation)
    invoked_output = sum(record.output_tokens for record in invocation)
    invoked_cost = sum((record.estimated_cost_usd for record in invocation), Decimal(0))
    lines = [
        "# Final-run model usage", "", f"Run: `{run.run_id}`", "",
        f"Output SHA-256: `{run.output_sha256}`", "",
        f"Evidence manifest SHA-256: `{run.evidence_manifest_sha256}`", "",
        f"Requests: {run.request_count}. Mode: {run.mode}. Degraded: {str(run.degraded).lower()}.", "",
        "This report separates new calls during this invocation from the full evidence lineage used to produce the output. Reused extraction calls retain their original timestamps and counters; deterministic replay makes no new calls.", "",
        f"Current invocation: {len(invocation)} new calls, {invoked_input} input tokens, {invoked_output} output tokens, {invoked_input + invoked_output} total tokens ({Decimal(invoked_input + invoked_output) / divisor:.2f} per request); estimated new-call cost USD {invoked_cost:.8f} ({invoked_cost / divisor:.8f} per request).", "",
        f"Reused extraction lineage: {len(run.reused_call_ids)} calls. The table below describes the complete inference lineage, including acquisition performed before this invocation.", "",
        "| Provider / model | Lineage calls | Retries | Input | Output | Cached input | Total tokens | Tokens/request | Cost USD | Cost/request USD | Latency ms |", 
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, records in sorted(grouped.items()):
        count_in = sum(record.input_tokens for record in records)
        count_out = sum(record.output_tokens for record in records)
        cached = sum(record.cached_tokens for record in records)
        cost = sum((record.estimated_cost_usd for record in records), Decimal(0))
        lines.append(f"| groq / {model} | {len(records)} | {sum(r.attempt > 1 for r in records)} | {count_in} | {count_out} | {cached} | {count_in + count_out} | {Decimal(count_in + count_out) / divisor:.2f} | {cost:.8f} | {cost / divisor:.8f} | {sum(r.latency_ms for r in records)} |")
    lines.extend([
        f"| **Overall** | {len(run.usage)} | {sum(r.attempt > 1 for r in run.usage)} | {total_in} | {total_out} | {total_cached} | {total_in + total_out} | {Decimal(total_in + total_out) / divisor:.2f} | {total_cost:.8f} | {total_cost / divisor:.8f} | {sum(r.latency_ms for r in run.usage)} |",
        "", f"Pipeline duration: {run.duration_ms} ms. Rate-limit waits in evidence lineage: {sum(r.rate_wait_ms for r in run.usage)} ms.",
        "", f"Calls without provider token counters: {sum(not r.usage_available for r in run.usage)}. Failed calls with unavailable counters are reported as unknown, not asserted to have zero billed usage.",
        "", "Billing assumption: configured free tier. Costs above are theoretical list-price estimates, not an invoice or a claim of actual billed spend.",
        "", f"Pricing retrieved {PRICING_DATE.isoformat()}: [Groq model table](https://console.groq.com/docs/models). GPT-OSS cached input uses the documented 50% discount.",
    ])
    lines.extend(["", "| Provider / model | New calls this invocation | New input | New output | New cost USD |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for model in sorted(grouped):
        current = [record for record in invocation if record.model == model]
        current_cost = sum((record.estimated_cost_usd for record in current), Decimal(0))
        lines.append(f"| groq / {model} | {len(current)} | {sum(record.input_tokens for record in current)} | {sum(record.output_tokens for record in current)} | {current_cost:.8f} |")
    lines.extend(["", "Pricing reference:", "", "| Model | Input USD / 1M | Output USD / 1M |", "| --- | ---: | ---: |"])
    lines.extend(f"| {model} | {price[0]} | {price[1]} |" for model, price in sorted(PRICES.items()))
    if not run.usage:
        lines.extend(["", "No hosted model was called for this degraded offline evidence run. This is not a strict multimodal submission result."])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_pipeline(
    dataset_dir: Path, output: Path, *, mode: str = "auto", strict_submission: bool = False,
    manifest: Path | None = None, cache_dir: Path | None = None, policy: str | None = None,
    samples: bool = False, resume: str | None = None,
    progress: Callable[[str], None] | None = None,
    usage_report_path: Path | None = None,
) -> RunManifest:
    started = time.monotonic()
    expected_output_hash: str | None = None
    if manifest is not None:
        try:
            raw_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvidenceError("Cannot read named manifest") from exc
        if raw_manifest.get("version") == "run-v1":
            previous = RunManifest.model_validate_json(manifest.read_text(encoding="utf-8"))
            if policy is not None and policy != previous.policy:
                raise EvidenceError("Replay policy differs from the named run manifest")
            policy = previous.policy
            if previous.code_hash != code_hash():
                raise EvidenceError("Replay implementation differs from the named run manifest")
            expected_output_hash = previous.output_sha256
            manifest = Path(previous.evidence_manifest_path)
    policy = policy or "mean_all"
    cache = (cache_dir or dataset_dir.resolve().parent / ".buy_or_wait").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    run_id = resume or uuid.uuid4().hex
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise InvariantError("Run ID must be 32 lowercase hexadecimal characters")
    implementation_hash = code_hash()
    run_dir = cache / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    telemetry = RecordingTelemetry(run_dir / "trace.jsonl")
    bundle: DatasetBundle | None = None
    evidence_cache: dict[str, EvidenceResult] = {}

    def check_budget() -> None:
        if time.monotonic() - started >= 2700:
            raise EvidenceError("Pipeline exceeded its 45-minute wall-time budget; extraction cache is retained")

    def get_bundle() -> DatasetBundle:
        nonlocal bundle
        if bundle is None:
            bundle = load_dataset(dataset_dir)
        return bundle

    def requests_for(state: PipelineState) -> tuple[Request, ...]:
        data = get_bundle()
        return data.sample_requests if state["samples"] else data.requests

    def evidence_for(state: PipelineState) -> EvidenceResult:
        key = state["evidence_manifest_path"]
        if key not in evidence_cache:
            evidence_cache[key] = load_evidence(Path(key), get_bundle(), requests_for(state))
        return evidence_cache[key]

    def traces_for(state: PipelineState) -> tuple[DecisionTrace, ...]:
        raw = json.loads(Path(state["traces_path"]).read_text(encoding="utf-8"))
        return tuple(DecisionTrace.model_validate_json(json.dumps(item)) for item in raw)

    def node(name: str, function: Callable[[PipelineState], dict[str, Any]]) -> RunnableLambda[PipelineState, dict[str, Any]]:
        def validated(state: PipelineState) -> dict[str, Any]:
            check_budget()
            StateBoundary.model_validate(state)
            if progress:
                progress(name)
            with telemetry.span(name, run_id=run_id):
                update = function(state)
                check_budget()
                StateBoundary.model_validate({**state, **update})
                return update
        return RunnableLambda(validated)

    def load_node(state: PipelineState) -> dict[str, Any]:
        data = get_bundle()
        if Path(state["output_path"]).resolve().is_relative_to(data.path):
            raise InvariantError("Output cannot overwrite any participant dataset file")
        selected = requests_for(state)
        resolved_mode = state["mode"]
        chosen_manifest = state.get("evidence_manifest_path", "")
        if chosen_manifest:
            load_evidence(Path(chosen_manifest), data, selected)
            resolved_mode = "replay"
        elif resolved_mode == "auto":
            existing = _matching_manifest(cache / "manifests", data, selected, strict_submission)
            if existing is not None:
                chosen_manifest, resolved_mode = str(existing), "replay"
            else:
                resolved_mode = "online" if os.environ.get("GROQ_API_KEY", "").strip() else "offline"
        if resolved_mode == "replay" and not chosen_manifest:
            raise EvidenceError("Replay requires a named frozen evidence manifest")
        return {"mode": resolved_mode, "evidence_manifest_path": chosen_manifest, "request_count": len(selected),
                "code_hash": implementation_hash, "dataset_fingerprint": digest(data.hashes)}

    def extraction_node(state: PipelineState) -> dict[str, Any]:
        data = get_bundle()
        fingerprint_before = extraction_fingerprint()
        # Freeze all evidence, including the five public-sample images, without loading gold labels.
        evidence = extract_evidence(data, data.all_requests, mode=cast(Literal["offline", "online"], state["mode"]),
                                    cache_dir=cache / "evidence", telemetry=telemetry)
        path = save_evidence(data, evidence, data.all_requests, cache / "manifests", fingerprint_before)
        return {"evidence_manifest_path": str(path), "degraded": evidence.degraded,
                "invocation_call_ids": list(evidence.fresh_call_ids)}

    def adjudication_node(state: PipelineState) -> dict[str, Any]:
        evidence = evidence_for(state)
        blank_ids = {event.event_id for event in get_bundle().events if event.amount is None}
        unresolved = blank_ids - set(evidence.resolved_amounts)
        if state["strict_submission"]:
            if evidence.degraded or evidence.partial or set(evidence.modalities) != {"messages", "images"} or unresolved or evidence.unresolved_event_ids:
                raise EvidenceError("Strict submission requires complete, non-degraded text and image evidence")
            selected_users = {request.user_id: request for request in requests_for(state)}
            required_sources = {message.message_id for message in get_bundle().messages
                                if message.user_id in selected_users and message.sent_at.date() <= selected_users[message.user_id].request_date}
            if not required_sources <= {fact.source_id for fact in evidence.facts}:
                raise EvidenceError("Strict evidence omits a relevant message source")
            resolutions = {resolution.event_id: resolution for resolution in evidence.resolutions}
            for event in get_bundle().events:
                if event.amount is None:
                    resolution = resolutions.get(event.event_id)
                    if resolution is None or resolution.amount != evidence.resolved_amounts[event.event_id] or resolution.currency != event.currency:
                        raise EvidenceError("Strict image amount lacks matching deterministic resolution lineage")
            if not evidence.capabilities or not evidence.usage:
                raise EvidenceError("Strict evidence is missing capability or usage lineage")
            if any(record.success and not record.usage_available for record in evidence.usage):
                raise EvidenceError("Successful model calls are missing token usage lineage")
            call_ids = {record.call_id for record in evidence.usage}
            if len(call_ids) != len(evidence.usage) or not set(evidence.fresh_call_ids) <= call_ids or not set(evidence.reused_call_ids) <= call_ids:
                raise EvidenceError("Evidence call lineage is duplicated or incomplete")
        return {"degraded": evidence.degraded}

    def finance_node(state: PipelineState) -> dict[str, Any]:
        data, evidence = get_bundle(), evidence_for(state)
        traces = tuple(analyze_request(data, request, evidence, policy=state["policy"]) for request in requests_for(state))
        if state["strict_submission"] and any(trace.degraded for trace in traces):
            raise EvidenceError("A financial forecast is degraded or unresolved")
        path = run_dir / "decisions.json"
        _json_write(path, [trace.model_dump(mode="json") for trace in traces])
        return {"traces_path": str(path), "degraded": state["degraded"] or any(trace.degraded for trace in traces)}

    def validation_node(state: PipelineState) -> dict[str, Any]:
        rows = tuple(trace.output for trace in traces_for(state))
        report = validate_output_rows(get_bundle(), requests_for(state), evidence_for(state), rows, policy=state["policy"])
        _json_write(run_dir / "validation.json", report.model_dump(mode="json"))
        if not report.valid:
            raise InvariantError("Independent financial validation failed: " + "; ".join(report.errors[:5]))
        # Replay recomputes all recommendations from the same frozen evidence, without a model call.
        second = tuple(analyze_request(get_bundle(), request, evidence_for(state), policy=state["policy"]).output for request in requests_for(state))
        if csv_bytes(second) != csv_bytes(rows):
            raise InvariantError("Deterministic replay produced different CSV bytes")
        return {"validation_passed": True, "replay_verified": True}

    def output_node(state: PipelineState) -> dict[str, Any]:
        path = Path(state["output_path"]).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = tuple(trace.output for trace in traces_for(state))
        data = csv_bytes(rows)
        if code_hash() != implementation_hash:
            raise InvariantError("Implementation changed during the run; rerun from the frozen evidence")
        if expected_output_hash and hashlib.sha256(data).hexdigest() != expected_output_hash:
            raise InvariantError("Replay bytes differ from the named final run")
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".output-", suffix=".csv", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        try:
            reloaded = load_output(temporary)
            report = validate_output_rows(get_bundle(), requests_for(state), evidence_for(state), reloaded, policy=state["policy"])
            if not report.valid:
                raise InvariantError("Written CSV failed independent validation")
            if temporary.read_bytes() != data:
                raise InvariantError("CSV byte verification failed")
            check_budget()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"output_sha256": hashlib.sha256(data).hexdigest()}

    def report_node(state: PipelineState) -> dict[str, Any]:
        evidence = evidence_for(state)
        path = run_dir / "run_manifest.json"
        report_path = usage_report_path or run_dir / "usage_report.md"
        if state["samples"] or (not state["strict_submission"] and (cache / "latest_strict_run.json").is_file()):
            report_path = run_dir / "usage_report.md"
        run = RunManifest(
            run_id=run_id, created_at=datetime.now(UTC), mode=state["mode"],
            strict_submission=state["strict_submission"], degraded=state["degraded"],
            unresolved_event_ids=evidence.unresolved_event_ids, request_count=state["request_count"],
            output_path=str(Path(state["output_path"]).resolve()), output_sha256=state["output_sha256"],
            evidence_manifest_path=state["evidence_manifest_path"],
            evidence_manifest_sha256=sha256_file(Path(state["evidence_manifest_path"])),
            usage_report_sha256="", validation_passed=True, replay_verified=True,
            policy=state["policy"], policy_hash=digest({"policy": state["policy"], "version": "recurrence-v1"}),
            code_hash=implementation_hash, dataset_hashes=get_bundle().hashes,
            duration_ms=int((time.monotonic() - started) * 1000), usage=evidence.usage,
            warnings=evidence.warnings, manifest_path=str(path), usage_report_path=str(report_path),
            invocation_call_ids=tuple(state.get("invocation_call_ids", [])),
            reused_call_ids=tuple(record.call_id for record in evidence.usage if record.call_id not in state.get("invocation_call_ids", [])),
        )
        write_usage_report(report_path, run)
        run = run.model_copy(update={"usage_report_sha256": sha256_file(report_path)})
        _json_write(path, run.model_dump(mode="json"))
        _json_write(cache / "latest_run.json", {"manifest_path": str(path)})
        if state["strict_submission"] and not state["samples"]:
            _json_write(cache / "latest_strict_run.json", {"manifest_path": str(path)})
        return {"manifest_path": str(path)}

    graph = StateGraph(PipelineState)
    graph.add_node("load_and_validate", node("load_and_validate", load_node))
    graph.add_node("evidence_extraction", node("evidence_extraction", extraction_node))
    graph.add_node("evidence_adjudication", node("evidence_adjudication", adjudication_node))
    graph.add_node("forecast_and_optimize", node("forecast_and_optimize", finance_node))
    graph.add_node("independent_output_validation", node("independent_output_validation", validation_node))
    graph.add_node("atomic_csv_write", node("atomic_csv_write", output_node))
    graph.add_node("evaluation_and_usage_reports", node("evaluation_and_usage_reports", report_node))
    graph.add_edge(START, "load_and_validate")
    graph.add_conditional_edges("load_and_validate", lambda state: "replay" if state["mode"] == "replay" else "extract",
                                {"replay": "evidence_adjudication", "extract": "evidence_extraction"})
    graph.add_edge("evidence_extraction", "evidence_adjudication")
    graph.add_edge("evidence_adjudication", "forecast_and_optimize")
    graph.add_edge("forecast_and_optimize", "independent_output_validation")
    graph.add_edge("independent_output_validation", "atomic_csv_write")
    graph.add_edge("atomic_csv_write", "evaluation_and_usage_reports")
    graph.add_edge("evaluation_and_usage_reports", END)
    initial: PipelineState = {
        "run_id": run_id, "dataset_dir": str(dataset_dir.resolve()), "output_path": str(output.resolve()),
        "cache_dir": str(cache), "mode": mode, "strict_submission": strict_submission,
        "samples": samples, "policy": policy, "evidence_manifest_path": str(manifest.resolve()) if manifest else "",
    }
    with SqliteSaver.from_conn_string(str(cache / "checkpoints.sqlite")) as saver:
        workflow = graph.compile(checkpointer=saver)
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        if resume:
            snapshot = workflow.get_state(config)
            if not snapshot.values or not snapshot.next:
                raise InvariantError("Resume requires an unfinished matching checkpoint")
            prior = StateBoundary.model_validate(snapshot.values)
            if prior.dataset_dir != str(dataset_dir.resolve()) or prior.output_path != str(output.resolve()):
                raise InvariantError("Resume paths differ from the checkpoint")
            if (prior.policy, prior.strict_submission, prior.samples) != (policy, strict_submission, samples):
                raise InvariantError("Resume settings differ from the checkpoint")
            if prior.code_hash != implementation_hash or prior.dataset_fingerprint != digest(get_bundle().hashes):
                raise InvariantError("Resume code or dataset differs from the checkpoint")
        final = workflow.invoke(None if resume else initial, config=config)
    return RunManifest.model_validate_json(Path(final["manifest_path"]).read_text(encoding="utf-8"))
