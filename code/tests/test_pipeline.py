"""End-to-end offline checks exercise checkpointing, disk CSV audit and replay."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_loaders import tiny_dataset

from buy_or_wait import pipeline
from buy_or_wait.errors import EvidenceError, InvariantError
from buy_or_wait.evidence_types import EvidenceResult, UsageRecord
from buy_or_wait.loaders import load_dataset, load_output
from buy_or_wait.models import DatasetBundle
from buy_or_wait.pipeline import load_evidence, run_pipeline


def test_pipeline_writes_exact_csv_and_replays(tmp_path: Path) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    output = tmp_path / "output.csv"
    first = run_pipeline(dataset, output, mode="offline", samples=False)
    assert first.validation_passed and first.replay_verified and first.degraded
    rows = load_output(output)
    assert len(rows) == 1
    second = run_pipeline(dataset, tmp_path / "replayed.csv", manifest=Path(first.evidence_manifest_path))
    assert first.output_sha256 == second.output_sha256
    assert output.read_bytes() == (tmp_path / "replayed.csv").read_bytes()
    assert not first.usage


def test_strict_rejects_degraded_without_replacing_existing_output(tmp_path: Path) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    output = tmp_path / "output.csv"
    output.write_text("preserve this previous candidate", encoding="utf-8")
    with pytest.raises(EvidenceError, match="Strict submission"):
        run_pipeline(dataset, output, mode="offline", strict_submission=True)
    assert output.read_text(encoding="utf-8") == "preserve this previous candidate"


def test_dataset_template_is_immutable(tmp_path: Path) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    previous = (dataset / "output.csv").read_bytes()
    with pytest.raises(InvariantError, match="overwrite"):
        run_pipeline(dataset, dataset / "output.csv", mode="offline")
    assert (dataset / "output.csv").read_bytes() == previous


def test_manifest_rejects_changed_inputs(tmp_path: Path) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    run = run_pipeline(dataset, tmp_path / "output.csv", mode="offline")
    path = dataset / "messages.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    bundle = load_dataset(dataset)
    with pytest.raises(EvidenceError, match="stale"):
        load_evidence(Path(run.evidence_manifest_path), bundle, bundle.requests)


def test_strict_named_run_restores_policy_and_exact_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    def fake_extract(bundle: DatasetBundle, *args: object, **kwargs: object) -> EvidenceResult:
        return EvidenceResult(source_hashes=bundle.hashes, capabilities={"text_models": ["test/model"]}, usage=(
            UsageRecord(call_id="synthetic-call", logical_call_id="synthetic-logical", model="test/model", stage="test",
                        success=True, input_tokens=100, output_tokens=10, timestamp=datetime.now(UTC)),
        ))
    monkeypatch.setattr(pipeline, "extract_evidence", fake_extract)
    report = tmp_path / "usage_report.md"
    first = run_pipeline(dataset, tmp_path / "strict.csv", mode="online", strict_submission=True,
                         policy="mean_all", usage_report_path=report)
    previous_report = report.read_bytes()
    second = run_pipeline(dataset, tmp_path / "second.csv", manifest=Path(first.manifest_path), usage_report_path=report)
    assert second.policy == "mean_all"
    assert first.output_sha256 == second.output_sha256
    assert report.read_bytes() == previous_report
    with pytest.raises(EvidenceError, match="policy differs"):
        run_pipeline(dataset, tmp_path / "bad.csv", manifest=Path(first.manifest_path), policy="last")


def test_extraction_fingerprint_blocks_stale_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    first = run_pipeline(dataset, tmp_path / "first.csv", mode="offline")
    monkeypatch.setattr(pipeline, "extraction_fingerprint", lambda: "changed-prompts-or-schema")
    with pytest.raises(EvidenceError, match="prompts, schemas"):
        run_pipeline(dataset, tmp_path / "second.csv", manifest=Path(first.evidence_manifest_path))


def test_resume_cannot_escape_run_directory(tmp_path: Path) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    with pytest.raises(InvariantError, match="Run ID"):
        run_pipeline(dataset, tmp_path / "output.csv", resume="../../outside")


def test_resume_rejects_changed_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    run_id = "a" * 32
    monkeypatch.setattr(pipeline.uuid, "uuid4", lambda: SimpleNamespace(hex=run_id))
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic interruption")
    original = pipeline.analyze_request
    monkeypatch.setattr(pipeline, "analyze_request", fail)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_pipeline(dataset, tmp_path / "output.csv", mode="offline")
    monkeypatch.setattr(pipeline, "analyze_request", original)
    with pytest.raises(InvariantError, match="settings differ"):
        run_pipeline(dataset, tmp_path / "output.csv", mode="offline", policy="last", resume=run_id)
    recovered = run_pipeline(dataset, tmp_path / "output.csv", mode="offline", resume=run_id)
    assert recovered.validation_passed and recovered.replay_verified


def test_usage_separates_acquisition_from_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    def fake_extract(bundle: DatasetBundle, *args: object, **kwargs: object) -> EvidenceResult:
        records = tuple(UsageRecord(call_id=identifier, logical_call_id=identifier, model="synthetic/model",
                                   stage="test", success=True, input_tokens=100, output_tokens=10,
                                   timestamp=datetime.now(UTC)) for identifier in ("cached-call", "new-call"))
        return EvidenceResult(source_hashes=bundle.hashes, capabilities={"text_models": ["synthetic/model"]},
                              usage=records, fresh_call_ids=("new-call",), reused_call_ids=("cached-call",))
    monkeypatch.setattr(pipeline, "extract_evidence", fake_extract)
    first = run_pipeline(dataset, tmp_path / "first.csv", mode="online", strict_submission=True)
    assert first.invocation_call_ids == ("new-call",)
    assert first.reused_call_ids == ("cached-call",)
    first_report = Path(first.usage_report_path).read_text(encoding="utf-8")
    assert "Current invocation: 1 new calls, 100 input tokens, 10 output tokens" in first_report
    assert first_report.count("| Model | Input USD / 1M | Output USD / 1M |") == 1
    second = run_pipeline(dataset, tmp_path / "second.csv", manifest=Path(first.manifest_path))
    assert not second.invocation_call_ids
    assert set(second.reused_call_ids) == {"cached-call", "new-call"}
    assert first.output_sha256 == second.output_sha256
    assert "Current invocation: 0 new calls" in Path(second.usage_report_path).read_text(encoding="utf-8")


def test_strict_rejects_partial_even_if_degraded_flag_is_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tiny_dataset(tmp_path / "dataset")
    def fake_extract(bundle: DatasetBundle, *args: object, **kwargs: object) -> EvidenceResult:
        return EvidenceResult(source_hashes=bundle.hashes, partial=True, modalities=("messages",))
    monkeypatch.setattr(pipeline, "extract_evidence", fake_extract)
    with pytest.raises(EvidenceError, match="Strict submission"):
        run_pipeline(dataset, tmp_path / "strict.csv", mode="online", strict_submission=True)
    assert not (tmp_path / "strict.csv").exists()
