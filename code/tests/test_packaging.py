from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from buy_or_wait.models import OUTPUT_COLUMNS
from buy_or_wait.packaging import (
    PackagingError,
    audit_source,
    inspect_archive,
    package_code,
    policy_hash,
    sha256_file,
    source_code_hash,
)


@pytest.fixture
def package_tree(tmp_path: Path) -> Path:
    code = tmp_path / "code"
    files = {
        "main.py": "print('example')\n", "README.md": "# Example runnable system\n",
        "requirements.txt": "pydantic==2.13.5\n", "evaluation/main.py": "print('evaluate')\n",
        "evaluation/usage_report.md": "# Usage\nCalls: 0\n", ".env.example": "GROQ_API_KEY=\n",
        "buy_or_wait/__init__.py": '"""Package."""\n', "tests/test_smoke.py": "def test_ok():\n    assert True\n",
        "dataset/private.csv": "sensitive corpus\n", "__pycache__/main.pyc": "ignored\n",
        ".env": "excluded private configuration\n",
        "reports/samples.json": "{}\n", "checkpoints/local.json": "{}\n",
        ".buy_or_wait/runs/manifest.json": "{}\n", ".ENV.PRIVATE.json": "{}\n",
    }
    for name, content in files.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return code


def lineage(code: Path) -> dict[str, object]:
    output = code.parent / "output.csv"
    evidence = code.parent / "evidence.json"
    output.write_text(",".join(OUTPUT_COLUMNS) + "\nexample,0,not_affordable,not_recommended,none,,none,Not safe.\n", encoding="utf-8")
    evidence.write_text('{"evidence": {}}\n', encoding="utf-8")
    return {
        "strict_submission": True, "degraded": False, "unresolved_event_ids": [],
        "validation_passed": True, "replay_verified": True, "request_count": 1,
        "output_path": str(output), "output_sha256": sha256_file(output),
        "evidence_manifest_path": str(evidence), "evidence_manifest_sha256": sha256_file(evidence),
        "usage_report_sha256": sha256_file(code / "evaluation/usage_report.md"),
        "code_hash": source_code_hash(code), "policy": "mean_last_3", "policy_hash": policy_hash("mean_last_3"),
    }


def test_reproducible_archive_excludes_corpus_runtime_and_private_files(package_tree: Path) -> None:
    manifest = lineage(package_tree)
    first = package_code(package_tree, package_tree.parent / "one.zip", manifest)
    second = package_code(package_tree, package_tree.parent / "two.zip", manifest)
    assert first.sha256 == second.sha256
    assert first.path.read_bytes() == second.path.read_bytes()
    assert "main.py" in first.files and ".env.example" in first.files
    assert all(not name.startswith(("dataset/", "reports/", "checkpoints/", "__pycache__/")) for name in first.files)
    assert ".env" not in first.files
    assert ".buy_or_wait/runs/manifest.json" not in first.files and ".ENV.PRIVATE.json" not in first.files
    assert inspect_archive(first.path) == first.files


@pytest.mark.parametrize("field,value", [("degraded", True), ("strict_submission", False),
                                        ("validation_passed", False), ("replay_verified", False),
                                        ("unresolved_event_ids", ["unresolved"]), ("request_count", 0)])
def test_strict_package_rejects_unfinished_run(package_tree: Path, field: str, value: object) -> None:
    manifest = lineage(package_tree)
    manifest[field] = value
    with pytest.raises(PackagingError):
        package_code(package_tree, package_tree.parent / "bad.zip", manifest)
    assert not (package_tree.parent / "bad.zip").exists()


def test_stale_usage_report_and_changed_output_block_package(package_tree: Path) -> None:
    manifest = lineage(package_tree)
    (package_tree / "evaluation/usage_report.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(PackagingError, match="usage report differs"):
        package_code(package_tree, package_tree.parent / "bad.zip", manifest)
    manifest = lineage(package_tree)
    (package_tree.parent / "output.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(PackagingError, match="output differs"):
        package_code(package_tree, package_tree.parent / "bad.zip", manifest)


def test_numbered_corpus_identifier_literal_is_rejected(package_tree: Path) -> None:
    forbidden = "request_" + str(987654321)
    (package_tree / "buy_or_wait/answers.py").write_text(f"ANSWER = {{'{forbidden}': 100}}\n", encoding="utf-8")
    assert any(finding.rule == "corpus_id_literal" for finding in audit_source(package_tree))


def test_secret_is_redacted_in_failure(package_tree: Path) -> None:
    token = "gsk_" + "A" * 42
    (package_tree / "README.md").write_text(token, encoding="utf-8")
    with pytest.raises(PackagingError) as failure:
        package_code(package_tree, package_tree.parent / "bad.zip", strict=False)
    assert token not in str(failure.value)
    assert "redacted" in str(failure.value)


def test_missing_required_file_and_archive_inside_source_rejected(package_tree: Path) -> None:
    with pytest.raises(PackagingError, match="outside"):
        package_code(package_tree, package_tree / "bad.zip", strict=False)
    (package_tree / ".env.example").unlink()
    with pytest.raises(PackagingError, match="required"):
        package_code(package_tree, package_tree.parent / "bad.zip", strict=False)


def test_archive_inspection_rejects_tampered_metadata_and_paths(package_tree: Path) -> None:
    output = package_tree.parent / "tampered.zip"
    with ZipFile(output, "w") as archive:
        archive.writestr("../main.py", "print('bad')")
    with pytest.raises(PackagingError):
        inspect_archive(output)


def test_package_hash_is_sha256_of_bytes(package_tree: Path) -> None:
    result = package_code(package_tree, package_tree.parent / "code.zip", strict=False)
    assert result.sha256 == hashlib.sha256(result.path.read_bytes()).hexdigest()


def test_changed_source_or_policy_blocks_strict_package(package_tree: Path) -> None:
    manifest = lineage(package_tree)
    manifest["policy"] = "last"
    with pytest.raises(PackagingError, match="policy fingerprint"):
        package_code(package_tree, package_tree.parent / "bad.zip", manifest)
    manifest = lineage(package_tree)
    (package_tree / "buy_or_wait/__init__.py").write_text('"""Changed after validation."""\n', encoding="utf-8")
    with pytest.raises(PackagingError, match="source changed"):
        package_code(package_tree, package_tree.parent / "bad.zip", manifest)
