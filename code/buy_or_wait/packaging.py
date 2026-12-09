"""Inspect source and build a deterministic, independently checked submission ZIP."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from .models import OUTPUT_COLUMNS


class PackagingError(ValueError):
    """An archive or its claimed final-run lineage cannot be verified."""


@dataclass(frozen=True)
class AuditFinding:
    path: str
    rule: str
    detail: str
    line: int | None = None


@dataclass(frozen=True)
class PackageResult:
    path: Path
    sha256: str
    files: tuple[str, ...]


REQUIRED_FILES = frozenset(
    {"main.py", "requirements.txt", "evaluation/main.py",
     "evaluation/usage_report.md", ".env.example"}
)
EXCLUDED_PARTS = frozenset(
    {"dataset", "data", "media", "node_modules", ".venv", "venv", "env",
     "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git",
     "build", "dist", "htmlcov", "coverage", "traces", "logs", "reports",
     "cache", "caches", "checkpoints", "manifests", ".cache", ".state", ".buy_or_wait", "artifacts"}
)
EXCLUDED_NAMES = frozenset(
    {"output.csv", ".env", ".coverage", "coverage.xml",
     "coverage.json", "poetry.lock", "uv.lock"}
)
ALLOWED_SUFFIXES = frozenset({".py", ".md", ".toml", ".txt", ".json", ".yaml", ".yml"})
ID_LITERAL = re.compile(r"(?<![A-Za-z0-9_])(?:request|image)_\d+(?![A-Za-z0-9_])")
SECRET_PATTERNS = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)authorization\s*[:=]\s*[\"']?bearer\s+[A-Za-z0-9_.-]{20,}"),
    re.compile(r"(?i)(?:api_key|secret_key|access_token|password)\s*[:=]\s*[\"'](?![\"']|\[REDACTED\]|your_|<|\$\{)[A-Za-z0-9_./+-]{16,}[\"']"),
)
PII_PATTERNS = (
    re.compile(r"(?i)\b(?:phone|mobile|account\s*(?:number|no)|tax\s*id|aadhar|aadhaar)\s*[:=]\s*[\"']?\+?[0-9][0-9 -]{7,}[0-9]"),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_code_hash(code_dir: Path) -> str:
    root = code_dir.resolve()
    candidates = [root / "main.py", root / "requirements.txt", root / "pyproject.toml"]
    candidates.extend((root / "buy_or_wait").rglob("*.py"))
    files = {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(candidates) if path.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def policy_hash(policy: str) -> str:
    payload = {"policy": policy, "version": "recurrence-v1"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _included(relative: PurePosixPath) -> bool:
    if any(part.lower() in EXCLUDED_PARTS for part in relative.parts):
        return False
    if relative.name.lower() in EXCLUDED_NAMES or relative.name.lower().startswith(".env.") and relative.name != ".env.example":
        return False
    if relative.name in {".env.example", "LICENSE", ".gitignore"}:
        return True
    return relative.suffix.lower() in ALLOWED_SUFFIXES


def _source_files(code_dir: Path) -> tuple[Path, ...]:
    result: list[Path] = []
    for directory, subdirs, names in os.walk(code_dir, followlinks=False):
        subdirs[:] = sorted(name for name in subdirs if name.lower() not in EXCLUDED_PARTS)
        current = Path(directory)
        for subdir in subdirs:
            if (current / subdir).is_symlink():
                raise PackagingError(f"Symlink is not permitted in package: {current / subdir}")
        for name in sorted(names):
            path = current / name
            relative = PurePosixPath(path.relative_to(code_dir).as_posix())
            if _included(relative):
                if path.is_symlink():
                    raise PackagingError(f"Symlink is not permitted in package: {relative}")
                result.append(path)
    return tuple(sorted(result, key=lambda path: path.relative_to(code_dir).as_posix()))


def audit_source(code_dir: Path) -> tuple[AuditFinding, ...]:
    """Conservative static evidence check; this is not a proof against all hardcoding."""
    findings: list[AuditFinding] = []
    for path in _source_files(code_dir.resolve()):
        relative = path.relative_to(code_dir.resolve()).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeError:
            findings.append(AuditFinding(relative, "encoding", "Package text must be UTF-8"))
            continue
        # The scanners themselves contain representative patterns, never credentials.
        for pattern in (*SECRET_PATTERNS, *PII_PATTERNS):
            match = pattern.search(content)
            if match:
                findings.append(AuditFinding(relative, "sensitive_literal", "Potential credential or personal identifier; value redacted", content.count("\n", 0, match.start()) + 1))
        production = path.suffix == ".py" and not relative.startswith(("tests/", "evaluation/"))
        if not production:
            continue
        try:
            tree = ast.parse(content, filename=relative)
        except SyntaxError as error:
            findings.append(AuditFinding(relative, "python_syntax", "Invalid Python source", error.lineno))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and ID_LITERAL.search(node.value):
                findings.append(AuditFinding(relative, "corpus_id_literal", "Production string contains a numbered request or image identifier", node.lineno))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                findings.append(AuditFinding(relative, "dynamic_execution", "Dynamic execution is incompatible with the fixed evidence graph", node.lineno))
    return tuple(findings)


def _manifest_mapping(run_manifest: Mapping[str, Any] | Path | Any) -> tuple[dict[str, Any], Path]:
    if isinstance(run_manifest, Path):
        try:
            value = json.loads(run_manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PackagingError("Final run manifest cannot be read") from error
        base = run_manifest.resolve().parent
    elif isinstance(run_manifest, Mapping):
        value = dict(run_manifest)
        base = Path.cwd()
    elif hasattr(run_manifest, "model_dump"):
        value = run_manifest.model_dump(mode="json")
        base = Path.cwd()
    else:
        raise PackagingError("A final-run manifest is required for strict packaging")
    if not isinstance(value, dict):
        raise PackagingError("Run manifest must contain a JSON object")
    return value, base


def _verify_hash(path: Path, expected: object, description: str) -> None:
    if not isinstance(expected, str) or re.fullmatch(r"[a-f0-9]{64}", expected) is None:
        raise PackagingError(f"Missing valid {description} SHA-256 in final-run manifest")
    if not path.is_file() or sha256_file(path) != expected:
        raise PackagingError(f"{description} differs from the final-run manifest")


def _verify_output_inventory(path: Path, request_count: int) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
            raise PackagingError("Final output header differs from the required schema")
        rows = list(reader)
    if len(rows) != request_count:
        raise PackagingError("Final output row count differs from the run manifest")
    ids = [row.get("request_id") for row in rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise PackagingError("Final output contains blank or duplicate request identifiers")
    if any(set(row) != set(OUTPUT_COLUMNS) or any(value is None for value in row.values()) for row in rows):
        raise PackagingError("Final output contains an incomplete or malformed CSV row")


def verify_run_lineage(code_dir: Path, run_manifest: Mapping[str, Any] | Path | Any) -> None:
    manifest, base = _manifest_mapping(run_manifest)
    if manifest.get("strict_submission") is not True or manifest.get("degraded") is not False:
        raise PackagingError("Only a successful strict, non-degraded full run may be packaged")
    if manifest.get("unresolved_event_ids") not in ([], ()):
        raise PackagingError("Unresolved amounts or missing evidence status in final run")
    for field in ("validation_passed", "replay_verified"):
        if manifest.get(field) is not True:
            raise PackagingError(f"Final run has not passed {field}")
    request_count = manifest.get("request_count")
    if type(request_count) is not int or request_count <= 0:
        raise PackagingError("Missing positive request_count in final-run manifest")
    if manifest.get("code_hash") != source_code_hash(code_dir):
        raise PackagingError("Production source changed after the final verified run")
    policy = manifest.get("policy")
    if not isinstance(policy, str) or not policy or manifest.get("policy_hash") != policy_hash(policy):
        raise PackagingError("Final recurrence policy fingerprint is missing or inconsistent")
    for prefix in ("output", "evidence_manifest"):
        raw_path = manifest.get(f"{prefix}_path")
        if not isinstance(raw_path, str) or not raw_path:
            raise PackagingError(f"Missing {prefix} path in final-run manifest")
        path = Path(raw_path)
        if not path.is_absolute():
            path = base / path
        _verify_hash(path, manifest.get(f"{prefix}_sha256"), prefix)
        if prefix == "output":
            _verify_output_inventory(path, request_count)
    _verify_hash(code_dir / "evaluation" / "usage_report.md", manifest.get("usage_report_sha256"), "usage report")


def inspect_archive(path: Path, expected_files: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Reopen the ZIP and validate names, contents, timestamps, and required files."""
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            names = tuple(entry.filename for entry in entries)
            if names != tuple(sorted(set(names))):
                raise PackagingError("Archive entries must be unique and lexically ordered")
            if expected_files is not None and names != expected_files:
                raise PackagingError("Archive differs from the source file inventory")
            if not REQUIRED_FILES.issubset(names):
                raise PackagingError(f"Archive missing required files: {sorted(REQUIRED_FILES.difference(names))}")
            for entry in entries:
                relative = PurePosixPath(entry.filename)
                if relative.is_absolute() or ".." in relative.parts or "\\" in entry.filename or ":" in entry.filename or entry.is_dir() or not _included(relative):
                    raise PackagingError(f"Forbidden archive path: {entry.filename}")
                if entry.date_time != (1980, 1, 1, 0, 0, 0) or entry.external_attr >> 16 != 0o100644:
                    raise PackagingError(f"Non-reproducible archive metadata: {entry.filename}")
                content = archive.read(entry).decode("utf-8")
                if any(pattern.search(content) for pattern in (*SECRET_PATTERNS, *PII_PATTERNS)):
                    raise PackagingError(f"Potential sensitive content in {entry.filename}; value redacted")
            corrupt = archive.testzip()
            if corrupt:
                raise PackagingError(f"Corrupt archive entry: {corrupt}")
            return names
    except (BadZipFile, UnicodeError) as error:
        raise PackagingError("Archive cannot be independently validated") from error


def package_code(
    code_dir: Path,
    output: Path,
    run_manifest: Mapping[str, Any] | Path | Any = None,
    *,
    strict: bool = True,
) -> PackageResult:
    code_dir = code_dir.resolve()
    output = output.resolve()
    if not code_dir.is_dir():
        raise PackagingError("Code directory does not exist")
    if output.is_relative_to(code_dir):
        raise PackagingError("Archive must be written outside the source code directory")
    if strict:
        verify_run_lineage(code_dir, run_manifest)
    findings = audit_source(code_dir)
    if findings:
        first = findings[0]
        raise PackagingError(f"Source audit failed: {first.path}:{first.line or 0}: {first.rule}: {first.detail}")
    snapshots = {path.relative_to(code_dir).as_posix(): path.read_bytes() for path in _source_files(code_dir)}
    missing = REQUIRED_FILES.difference(snapshots)
    if missing:
        raise PackagingError(f"Missing required package files: {sorted(missing)}")
    if not snapshots["evaluation/usage_report.md"].strip():
        raise PackagingError("Required usage report is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".submission-", suffix=".zip", delete=False) as handle:
            temporary = Path(handle.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(snapshots.items()):
                entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.compress_type = ZIP_DEFLATED
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compresslevel=9)
        names = inspect_archive(temporary, tuple(sorted(snapshots)))
        os.replace(temporary, output)
        temporary = None
        return PackageResult(output, sha256_file(output), names)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
