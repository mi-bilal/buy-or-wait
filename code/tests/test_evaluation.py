from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from test_engine import START, request
from test_loaders import tiny_dataset, write_rows
from typer.testing import CliRunner

from buy_or_wait import pipeline
from buy_or_wait.errors import EvidenceError
from buy_or_wait.evidence_types import EvidenceResult
from buy_or_wait.loaders import load_dataset
from buy_or_wait.models import OUTPUT_COLUMNS, DatasetBundle, OutputRow, Request
from evaluation import main as evaluation_cli
from evaluation.evaluator import EvaluationError, score_predictions, select_policy, stratified_folds


def row(index: int, amount: str = "12.50", explanation: str = "The requested payment is not safe.") -> OutputRow:
    return OutputRow(
        request_id=f"request_{900000 + index}", amount_safe_to_pay=Decimal(amount),
        affordability_status="not_affordable", recommended_payment_method="not_recommended",
        payment_plan="none", earliest_date_for_full_payment=None,
        spending_changes_needed="none", decision_explanation=explanation,
    )


def test_amount_metrics_are_exact_decimals_and_prose_is_separate() -> None:
    expected = [row(1, "0.10"), row(2, "0.20")]
    actual = [row(2, "0.22"), row(1, "0.11", "Different grounded wording.")]
    report = score_predictions(expected, actual, {item.request_id: Decimal("1") for item in expected})
    assert report.amount.mae == Decimal("0.015")
    assert report.amount.median_absolute_error == Decimal("0.015")
    assert report.amount.p90_absolute_error == Decimal("0.02")
    assert report.exact_counts["recommended_payment_method"] == 2
    assert report.exact_counts["decision_explanation"] == 1
    assert report.full_row_exact_count == 0


def test_different_explanations_do_not_reduce_decision_accuracy() -> None:
    report = score_predictions([row(1)], [row(1, explanation="A second valid explanation.")])
    assert report.decision_exact_count == 1
    assert report.full_row_exact_count == 0


def test_semantic_plan_comparison_does_not_hide_format_mismatch() -> None:
    expected = row(1).model_copy(update={"payment_plan": "2026-01-01:1"})
    actual = row(1).model_copy(update={"payment_plan": "2026-01-01:1.00"})
    report = score_predictions([expected], [actual])
    assert report.semantic_plan_match_count == 1
    assert report.exact_counts["payment_plan"] == 0


@pytest.mark.parametrize("actual", [[row(2)], [row(1), row(1)]])
def test_misaligned_and_duplicate_predictions_fail(actual: list[OutputRow]) -> None:
    with pytest.raises(EvaluationError):
        score_predictions([row(1)], actual)


def test_slices_keep_correct_denominators() -> None:
    truth = [row(1), row(2)]
    prediction = [row(1), row(2, "4")]
    report = score_predictions(truth, prediction, metadata={truth[0].request_id: {"currency": "USD"}, truth[1].request_id: {"currency": "INR"}})
    assert report.slices["currency=USD"]["decision_exact_rate"] == 1
    assert report.slices["currency=INR"]["decision_exact_rate"] == 0


def test_folds_are_disjoint_complete_and_order_independent() -> None:
    metadata = {f"case-{index}": {"currency": ("USD", "INR", "EUR")[index % 3],
                                 "method": ("full", "wait")[index % 2]} for index in range(25)}
    folds = stratified_folds(metadata)
    assert folds == stratified_folds(dict(reversed(list(metadata.items()))))
    assert sorted(key for fold in folds for key in fold) == sorted(metadata)
    assert all(len(fold) == 5 for fold in folds)


def test_calibration_requires_meaningful_non_regressing_improvement() -> None:
    truth = [row(1, "10"), row(2, "20")]
    baseline = score_predictions(truth, [row(1, "9"), row(2, "19")])
    small_gain = score_predictions(truth, [row(1, "9.01"), row(2, "19.01")])
    large_gain = score_predictions(truth, [row(1, "9.5"), row(2, "19.5")])
    assert select_policy({"mean_last_3": baseline, "last": small_gain}) == "mean_last_3"
    assert select_policy({"mean_last_3": baseline, "last": large_gain}) == "last"
    wrong_method = row(1, "10").model_copy(update={"recommended_payment_method": "wait"})
    regression = score_predictions(truth, [wrong_method, row(2, "20")])
    assert select_policy({"mean_last_3": baseline, "last": regression}) == "mean_last_3"


def test_contract_failure_disqualifies_policy() -> None:
    truth = [row(1)]
    baseline = score_predictions(truth, [row(1, "10")])
    invalid = score_predictions(truth, truth, validation_errors=["unsafe ledger"])
    assert select_policy({"mean_last_3": baseline, "last": invalid}) == "mean_last_3"


@pytest.fixture()
def sample_dataset(tmp_path: Path) -> Path:
    """Generate simple public examples; no corpus labels enter these tests."""
    dataset = tiny_dataset(tmp_path / "dataset")
    samples = []
    for index in range(2):
        sample_request = request().model_copy(update={"request_id": f"request_{9100 + index}"})
        output = OutputRow(
            request_id=sample_request.request_id, amount_safe_to_pay=Decimal("400"),
            affordability_status="affordable_now", recommended_payment_method="full_payment",
            payment_plan=f"{START}:400", earliest_date_for_full_payment=START,
            spending_changes_needed="none", decision_explanation="Synthetic affordable purchase.",
        )
        samples.append({**sample_request.model_dump(mode="json"), **output.csv_dict()})
    write_rows(dataset / "sample_requests.csv", tuple(Request.model_fields) + OUTPUT_COLUMNS[1:], samples)
    return dataset


@pytest.fixture()
def frozen_evidence(sample_dataset: Path, tmp_path: Path) -> Path:
    bundle = load_dataset(sample_dataset)
    evidence = EvidenceResult(source_hashes=bundle.hashes, degraded=True)
    return pipeline.save_evidence(bundle, evidence, bundle.all_requests, tmp_path / "frozen")


def test_evaluation_dotenv_preserves_existing_environment_and_disables_remote_tracing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = tmp_path / "working"
    cwd.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    (cwd / ".env").write_text("GROQ_API_KEY=synthetic-cwd-value\nTEST_EVALUATION_CWD=loaded\n", encoding="utf-8")
    (root / ".env").write_text("GROQ_API_KEY=synthetic-project-value\nTEST_EVALUATION_ROOT=loaded\n", encoding="utf-8")
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(evaluation_cli, "__file__", str(root / "code" / "evaluation" / "main.py"))
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-exported-value")
    monkeypatch.delenv("TEST_EVALUATION_CWD", raising=False)
    monkeypatch.delenv("TEST_EVALUATION_ROOT", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    evaluation_cli.configure_environment()
    assert os.environ["GROQ_API_KEY"] == "synthetic-exported-value"
    assert os.environ["TEST_EVALUATION_CWD"] == os.environ["TEST_EVALUATION_ROOT"] == "loaded"
    assert os.environ["LANGSMITH_TRACING"] == os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_evaluation_dotenv_working_directory_precedes_project_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    working = tmp_path / "working"
    working.mkdir()
    (working / ".env").write_text("GROQ_API_KEY=synthetic-cwd-value\n", encoding="utf-8")
    (tmp_path / ".env").write_text("GROQ_API_KEY=synthetic-project-value\n", encoding="utf-8")
    monkeypatch.chdir(working)
    monkeypatch.setattr(evaluation_cli, "__file__", str(tmp_path / "code" / "evaluation" / "main.py"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    evaluation_cli.configure_environment()
    assert os.environ["GROQ_API_KEY"] == "synthetic-cwd-value"


@pytest.mark.parametrize("command", ["samples", "calibrate", "ablations"])
def test_frozen_manifest_cli_never_calls_provider(
    command: str, sample_dataset: Path, frozen_evidence: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_extract = evaluation_cli.extract_evidence
    observed_modes = []

    def offline_only(bundle: DatasetBundle, requests: tuple[Request, ...], **kwargs: Any) -> EvidenceResult:
        observed_modes.append(kwargs["mode"])
        assert kwargs["mode"] == "offline", "Frozen evaluation must not invoke online extraction"
        return original_extract(bundle, requests, **kwargs)

    monkeypatch.setattr(evaluation_cli, "extract_evidence", offline_only)
    monkeypatch.setattr(evaluation_cli, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-no-network-value")
    output = tmp_path / f"{command}.json"
    arguments = [command, "--dataset-dir", str(sample_dataset), "--manifest", str(frozen_evidence),
                 "--mode", "online", "--output", str(output), "--cache-dir", str(tmp_path / "unused-cache")]
    if command == "calibrate":
        arguments.extend(["--folds", "2"])
    result = CliRunner().invoke(evaluation_cli.app, arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    assert "synthetic-no-network-value" not in result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    if command == "samples":
        assert report["count"] == 2 and report["degraded"]
        assert not observed_modes
    elif command == "calibrate":
        assert report["out_of_fold"]["count"] == 2
        assert all(value["degraded"] for value in report["all_sample_policy_metrics"].values())
        assert all(value["heldout_metrics"]["degraded"] for value in report["folds"])
        assert not observed_modes
    else:
        assert set(report["ablations"]) == {"structured_only", "deterministic_messages", "full_evidence",
                                             "vision_without_messages", "llm_messages_without_vision"}
        assert observed_modes == ["offline"]


def test_frozen_evaluation_rejects_stale_dataset(
    sample_dataset: Path, frozen_evidence: Path, tmp_path: Path,
) -> None:
    messages = sample_dataset / "messages.csv"
    messages.write_text(messages.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(EvidenceError, match="stale"):
        evaluation_cli._evidence(load_dataset(sample_dataset), "online", tmp_path, frozen_evidence)


def test_frozen_evaluation_rejects_evaluation_only_coverage(sample_dataset: Path, tmp_path: Path) -> None:
    bundle = load_dataset(sample_dataset)
    path = pipeline.save_evidence(bundle, EvidenceResult(source_hashes=bundle.hashes), bundle.requests, tmp_path / "frozen")
    with pytest.raises(EvidenceError, match="cover"):
        evaluation_cli._evidence(bundle, "online", tmp_path, path)


def test_frozen_evaluation_rejects_stale_extraction(
    sample_dataset: Path, frozen_evidence: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "extraction_fingerprint", lambda: "changed-source")
    with pytest.raises(EvidenceError, match="prompts, schemas"):
        evaluation_cli._evidence(load_dataset(sample_dataset), "online", tmp_path, frozen_evidence)


def test_named_run_restores_policy_and_supports_relative_evidence_paths(
    sample_dataset: Path, tmp_path: Path,
) -> None:
    run = pipeline.run_pipeline(sample_dataset, tmp_path / "output.csv", mode="offline", samples=True,
                                policy="mean_all", usage_report_path=tmp_path / "usage_report.md")
    path = Path(run.manifest_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["evidence_manifest_path"] = os.path.relpath(run.evidence_manifest_path, path.parent)
    path.write_text(json.dumps(raw), encoding="utf-8")
    evidence_path, policy = evaluation_cli._manifest_details(path)
    assert evidence_path.resolve() == Path(run.evidence_manifest_path).resolve()
    assert policy == "mean_all"
    assert evaluation_cli._selected_policy(None, path) == "mean_all"
    assert evaluation_cli._evidence(load_dataset(sample_dataset), "online", tmp_path, path).degraded
    with pytest.raises(EvidenceError, match="policy differs"):
        evaluation_cli._selected_policy("last", path)


@pytest.mark.parametrize("command", ["samples", "ablations"])
def test_named_run_cli_uses_frozen_policy_for_every_variant(
    command: str, sample_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = pipeline.run_pipeline(sample_dataset, tmp_path / "predictions.csv", mode="offline", samples=True,
                                policy="mean_all", usage_report_path=tmp_path / "usage_report.md")
    original_samples = evaluation_cli.run_samples
    selected_policies = []

    def record_policy(bundle: DatasetBundle, evidence: EvidenceResult, policy: str) -> Any:
        selected_policies.append(policy)
        return original_samples(bundle, evidence, policy)

    monkeypatch.setattr(evaluation_cli, "run_samples", record_policy)
    monkeypatch.setattr(evaluation_cli, "load_dotenv", lambda *args, **kwargs: False)
    result = CliRunner().invoke(evaluation_cli.app, [command, "--dataset-dir", str(sample_dataset),
        "--manifest", run.manifest_path, "--output", str(tmp_path / "report.json"),
        "--cache-dir", str(tmp_path / "cache")])
    assert result.exit_code == 0, (result.output, result.exception)
    assert selected_policies == ["mean_all"] * (5 if command == "ablations" else 1)


def test_invalid_manifest_does_not_replace_previous_evaluation_report(
    sample_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "report.json"
    output.write_text("previous-evaluation", encoding="utf-8")
    monkeypatch.setattr(evaluation_cli, "load_dotenv", lambda *args, **kwargs: False)
    result = CliRunner().invoke(evaluation_cli.app, ["samples", "--dataset-dir", str(sample_dataset),
        "--manifest", str(tmp_path / "missing-manifest.json"), "--output", str(output)])
    assert result.exit_code != 0
    assert isinstance(result.exception, EvidenceError)
    assert output.read_text(encoding="utf-8") == "previous-evaluation"


@pytest.mark.parametrize("field", ["evidence_manifest_sha256", "code_hash", "policy_hash"])
def test_named_run_rejects_changed_lineage(sample_dataset: Path, tmp_path: Path, field: str) -> None:
    run = pipeline.run_pipeline(sample_dataset, tmp_path / "output.csv", mode="offline", samples=True,
                                usage_report_path=tmp_path / "usage_report.md")
    path = Path(run.manifest_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw[field] = "0" * 64
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(EvidenceError):
        evaluation_cli._manifest_details(path)


@pytest.mark.parametrize("content", ["not-json", "[]", '{"version":"run-v1"}'])
def test_named_manifest_errors_do_not_expose_payload(tmp_path: Path, content: str) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EvidenceError, match="Cannot read the named evaluation manifest") as error:
        evaluation_cli._manifest_details(path)
    assert str(error.value) == "Cannot read the named evaluation manifest"
