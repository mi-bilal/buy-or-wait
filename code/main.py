"""Terminal entry point. With no arguments, run the complete automatic workflow."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from buy_or_wait.errors import BuyOrWaitError, ExitCode
from buy_or_wait.evidence import extract_evidence
from buy_or_wait.groq_client import GroqError
from buy_or_wait.loaders import load_dataset, load_output
from buy_or_wait.observability import RecordingTelemetry
from buy_or_wait.packaging import PackagingError, package_code
from buy_or_wait.pipeline import (
    RunManifest,
    extraction_fingerprint,
    load_evidence,
    run_pipeline,
    save_evidence,
)
from buy_or_wait.validation import validate_output_rows

app = typer.Typer(no_args_is_help=False, pretty_exceptions_enable=False, help="Buy or Wait: auditable financial planning from local evidence.")
console = Console()
DatasetOption = Annotated[Path, typer.Option("--dataset-dir", help="Participant dataset directory.")]
OutputOption = Annotated[Path, typer.Option("--output", help="Output artifact path.")]
CacheOption = Annotated[Path | None, typer.Option("--cache-dir", help="Local evidence, traces and checkpoints.")]


def configure_environment() -> None:
    # Values are loaded into the process environment, never echoed or put in graph state.
    load_dotenv(Path.cwd() / ".env", override=False)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _cache(dataset_dir: Path, supplied: Path | None) -> Path:
    return supplied or dataset_dir.resolve().parent / ".buy_or_wait"


def _latest(cache: Path) -> Path:
    pointer = cache / "latest_run.json"
    if not pointer.is_file():
        raise BuyOrWaitError("No completed local run; generate predictions first")
    return Path(json.loads(pointer.read_text(encoding="utf-8"))["manifest_path"])


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    configure_environment()
    if ctx.invoked_subcommand is None:
        run()


@app.command()
def preflight(dataset_dir: DatasetOption = Path("dataset")) -> None:
    """Validate every CSV, join, dated FX reference and linked PNG without model calls."""
    bundle = load_dataset(dataset_dir)
    table = Table("Validated input", "Count")
    for name, count in (
        ("Profiles", len(bundle.profiles)), ("Financial events", len(bundle.events)),
        ("Evaluation requests", len(bundle.requests)), ("Public samples", len(bundle.sample_requests)),
        ("Payment options", len(bundle.payment_options)), ("Messages", len(bundle.messages)),
        ("Local images", len(bundle.images)), ("Hashed input files", len(bundle.hashes)),
    ):
        table.add_row(name, str(count))
    console.print(table)
    console.print("[green]All preflight checks passed.[/green]")


@app.command()
def extract(
    dataset_dir: DatasetOption = Path("dataset"),
    mode: Annotated[str, typer.Option(help="online or offline")] = "online",
    cache_dir: CacheOption = None,
    modality: Annotated[list[str] | None, typer.Option("--modality", help="Acquire messages or images independently; repeat to select both.")] = None,
) -> None:
    """Extract and freeze evidence for all supplied requests, without using sample labels."""
    if mode not in {"online", "offline"}:
        raise BuyOrWaitError("Extraction mode must be online or offline")
    selected_modalities = tuple(modality or ("messages", "images"))
    if not set(selected_modalities) <= {"messages", "images"}:
        raise BuyOrWaitError("Modality must be messages or images")
    bundle = load_dataset(dataset_dir)
    cache = _cache(dataset_dir, cache_dir)
    telemetry = RecordingTelemetry(cache / "extraction.jsonl")
    fingerprint_before = extraction_fingerprint()
    evidence = extract_evidence(bundle, bundle.all_requests, mode=mode, cache_dir=cache / "evidence", telemetry=telemetry, modalities=selected_modalities)  # type: ignore[arg-type]
    if set(selected_modalities) != {"messages", "images"}:
        partial = cache / "partials" / ("-".join(selected_modalities) + ".json")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(evidence.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"Partial evidence: {partial}")
        console.print(f"Facts: {len(evidence.facts)}; resolved images: {len(evidence.resolved_amounts)}; unresolved images: {len(evidence.unresolved_event_ids)}")
        console.print("[yellow]Partial acquisition is cached; combine all modalities before strict submission.[/yellow]")
        return
    manifest = save_evidence(bundle, evidence, bundle.all_requests, cache / "manifests", fingerprint_before)
    console.print(f"Evidence manifest: {manifest}")
    console.print(f"Facts: {len(evidence.facts)}; resolved images: {len(evidence.resolved_amounts)}; degraded: {evidence.degraded}")
    if evidence.degraded:
        console.print("[yellow]This evidence cannot pass strict submission gates.[/yellow]")


@app.command()
def run(
    dataset_dir: DatasetOption = Path("dataset"), output: OutputOption = Path("output.csv"),
    mode: Annotated[str, typer.Option(help="auto, online, offline or replay")] = "auto",
    strict_submission: Annotated[bool, typer.Option("--strict-submission")] = False,
    manifest: Annotated[Path | None, typer.Option(help="Named frozen evidence manifest")] = None,
    cache_dir: CacheOption = None,
    policy: Annotated[str | None, typer.Option(help="Globally selected recurrence amount estimator")] = None,
    resume: Annotated[str | None, typer.Option(help="Resume an unfinished local checkpoint run ID")] = None,
) -> None:
    """Generate one independently validated prediction for every evaluation request."""
    if mode not in {"auto", "online", "offline", "replay"}:
        raise BuyOrWaitError("Unknown evidence mode")
    result = run_pipeline(dataset_dir, output, mode=mode, strict_submission=strict_submission,
                          manifest=manifest, cache_dir=cache_dir, policy=policy, resume=resume,
                          progress=lambda stage: console.print(f"[dim]{stage}[/dim]"),
                          usage_report_path=Path(__file__).resolve().parent / "evaluation" / "usage_report.md")
    console.print(f"Wrote {result.request_count} rows: {result.output_path}")
    console.print(f"Output SHA-256: {result.output_sha256}")
    console.print(f"Run manifest: {result.manifest_path}")
    console.print("[green]Independent validation and byte-identical replay passed.[/green]")
    if result.degraded:
        console.print("[yellow]DEGRADED: valid development output; strict submission and packaging are blocked.[/yellow]")


@app.command()
def replay(
    manifest: Annotated[Path, typer.Option(help="Frozen evidence manifest")],
    dataset_dir: DatasetOption = Path("dataset"), output: OutputOption = Path("output.csv"),
    strict_submission: Annotated[bool, typer.Option("--strict-submission")] = False,
    cache_dir: CacheOption = None, policy: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Recompute deterministic predictions from a named manifest without model calls."""
    run(dataset_dir, output, "replay", strict_submission, manifest, cache_dir, policy)


@app.command(name="inspect")
def inspect_request(
    request_id: Annotated[str, typer.Option("--request-id")],
    dataset_dir: DatasetOption = Path("dataset"), cache_dir: CacheOption = None,
) -> None:
    """Show the local financial trace for a completed request."""
    manifest = _latest(_cache(dataset_dir, cache_dir))
    traces = json.loads((manifest.parent / "decisions.json").read_text(encoding="utf-8"))
    found = next((trace for trace in traces if trace["output"]["request_id"] == request_id), None)
    if found is None:
        raise BuyOrWaitError("Request was not part of the latest run")
    console.print_json(data={
        "output": found["output"], "chosen_plan": found["chosen_plan"], "simulation": found["simulation"],
        "candidate_count": found["candidate_count"], "rejected_count": found["rejected_count"],
        "warnings": found["warnings"], "forecast_warnings": found["forecast"]["warnings"],
    })


@app.command()
def validate(
    dataset_dir: DatasetOption = Path("dataset"), output: OutputOption = Path("output.csv"),
    manifest: Annotated[Path | None, typer.Option()] = None, cache_dir: CacheOption = None,
) -> None:
    """Reload output bytes and reconstruct every plan independently."""
    bundle = load_dataset(dataset_dir)
    run = RunManifest.model_validate_json(_latest(_cache(dataset_dir, cache_dir)).read_text(encoding="utf-8"))
    evidence = load_evidence(manifest or Path(run.evidence_manifest_path), bundle, bundle.requests)
    report = validate_output_rows(bundle, bundle.requests, evidence, load_output(output), policy=run.policy)
    if not report.valid:
        console.print_json(report.model_dump_json())
        raise typer.Exit(int(ExitCode.INVARIANT))
    console.print(f"[green]Independently validated {report.checked_rows} rows.[/green]")


@app.command()
def package(
    output: OutputOption = Path("code.zip"), dataset_dir: DatasetOption = Path("dataset"),
    manifest: Annotated[Path | None, typer.Option(help="Final strict run manifest")] = None,
    cache_dir: CacheOption = None,
) -> None:
    """Create and inspect a reproducible archive after all strict submission gates pass."""
    cache = _cache(dataset_dir, cache_dir)
    strict_pointer = cache / "latest_strict_run.json"
    final_manifest = manifest
    if final_manifest is None and strict_pointer.is_file():
        final_manifest = Path(json.loads(strict_pointer.read_text(encoding="utf-8"))["manifest_path"])
    result = package_code(Path(__file__).resolve().parent, output,
                          run_manifest=final_manifest or _latest(cache), strict=True)
    console.print(f"Created {result.path}; SHA-256: {result.sha256}; files: {len(result.files)}")


def main() -> None:
    try:
        app()
    except BuyOrWaitError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(int(exc.code)) from None
    except GroqError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(int(ExitCode.MODEL)) from None
    except PackagingError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(int(ExitCode.PACKAGE)) from None


if __name__ == "__main__":
    main()
