"""SHA-256 manifest generation and verification utilities for Project ATLAS."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
MANIFEST_REL_PATHS = {
    "audit/sha256_manifest.txt",
    "audit/sprint02_sha256_manifest.txt",
    "audit/sprint03_sha256_manifest.txt",
    "audit/sprint04_sha256_manifest.txt",
    "audit/sprint05_sha256_manifest.txt",
    "audit/sprint06_sha256_manifest.txt",
    "audit/sprint07_sha256_manifest.txt",
    "audit/sprint08_sha256_manifest.txt",
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def collect_tracked_files(repo_root: Path, manifest_rel_path: str = "audit/sha256_manifest.txt") -> list[Path]:
    """Collect all repository files deterministically, excluding git internals, caches, and manifest files."""
    excluded_manifests = set(MANIFEST_REL_PATHS) | {manifest_rel_path.replace("\\", "/")}
    collected: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        rel_posix = path.relative_to(repo_root).as_posix()
        if rel_posix in excluded_manifests:
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        collected.append(path)
    collected.sort(key=lambda p: p.relative_to(repo_root).as_posix())
    return collected


def generate_sha256_manifest(
    repo_root: Path,
    manifest_rel_path: str = "audit/sha256_manifest.txt",
) -> Path:
    """Generate SHA-256 manifest in standard `sha256sum` format (`<hash>  <rel_posix_path>`)."""
    files = collect_tracked_files(repo_root, manifest_rel_path=manifest_rel_path)
    lines: list[str] = []
    for file_path in files:
        rel_posix = file_path.relative_to(repo_root).as_posix()
        digest = sha256_file(file_path)
        lines.append(f"{digest}  {rel_posix}")

    manifest_path = repo_root / manifest_rel_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return manifest_path


def verify_sha256_manifest(
    repo_root: Path,
    manifest_rel_path: str = "audit/sha256_manifest.txt",
) -> dict[str, Any]:
    """Verify every entry in the SHA-256 manifest and check for unlisted tracked files."""
    manifest_path = repo_root / manifest_rel_path
    if not manifest_path.exists():
        return {
            "passed": False,
            "total_entries": 0,
            "verified_entries": 0,
            "mismatches": ["Manifest file missing"],
            "missing_files": [],
            "unlisted_files": [],
        }

    raw_lines = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    mismatches: list[str] = []
    missing_files: list[str] = []
    listed_paths: set[str] = set()
    verified = 0

    for line in raw_lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            mismatches.append(f"Malformed line: {line}")
            continue
        expected_hash, rel_posix = parts
        listed_paths.add(rel_posix)
        target = repo_root / Path(rel_posix)
        if not target.exists():
            missing_files.append(rel_posix)
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            mismatches.append(f"{rel_posix}: expected {expected_hash}, got {actual_hash}")
        else:
            verified += 1

    actual_files = {
        p.relative_to(repo_root).as_posix()
        for p in collect_tracked_files(repo_root, manifest_rel_path=manifest_rel_path)
    }
    unlisted = sorted(actual_files - listed_paths)

    passed = (
        len(raw_lines) > 0
        and verified == len(raw_lines)
        and not mismatches
        and not missing_files
        and not unlisted
    )
    return {
        "passed": passed,
        "total_entries": len(raw_lines),
        "verified_entries": verified,
        "mismatches": mismatches,
        "missing_files": missing_files,
        "unlisted_files": unlisted,
    }
