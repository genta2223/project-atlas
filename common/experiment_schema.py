"""Unified JSON schema, builder, and AST-clean validator for Project ATLAS experiments."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "atlas.experiment.v1"
VALID_TRACKS = (
    "prism",
    "vortex",
    "holonomy",
    "prism_holonomy",
    "vortex_holonomy",
    "ensemble",
    "discovery_e1",
    "discovery_e2",
    "discovery_e3",
    "discovery_x1",
    "discovery_x2",
    "discovery_x3",
    "discovery_y1",
    "discovery_y2",
    "discovery_y3",
    "discovery_z1",
    "discovery_z2",
    "discovery_z3",
    "discovery_w1",
    "discovery_w2",
    "discovery_w3",
    "discovery_u1",
    "discovery_u2",
    "discovery_u3",
)
VALID_VERDICTS = ("PASS", "FAIL", "PARTIAL", "DISCOVERY_LOGGED")
VALID_GO_NOGO = ("GO", "STRONG GO", "NO-GO", "CONDITIONAL-GO", "PIVOT", "DISCOVERY_LOCKED")
VALID_ECR_STATES = (
    "STRUCTURAL_TRAP",
    "QUANTIZATION_TRAP",
    "ESCAPE_WITHOUT_CAPTURE",
    "TRANSIENT_CAPTURE",
    "DURABLE_CAPTURE",
    "LIMIT_CYCLE",
    "DIVERGED",
    "CENSORED",
)
VALID_FAILURE_TYPES = (
    "STRUCTURAL",
    "FINITE_TIME",
    "FINITE_PRECISION",
    "NOISE_LIMITED",
    "OBSERVATION_LIMITED",
    "SUCCESS",
)

REQUIRED_TOP_LEVEL_KEYS = (
    "schema_version",
    "project",
    "sprint",
    "track",
    "experiment_id",
    "title",
    "timestamp_utc",
    "environment",
    "precision",
    "unifying_proposition",
    "positive_case",
    "negative_controls",
    "metrics",
    "verdict",
    "go_nogo",
    "notes",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def check_zero_ast_asserts(py_paths: list[Path]) -> dict[str, Any]:
    """Scan Python files via AST to ensure zero `assert` statements exist in production scripts."""
    counts: dict[str, int] = {}
    total_asserts = 0
    for path in py_paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        count = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        counts[path.as_posix()] = count
        total_asserts += count
    return {
        "total_asserts": total_asserts,
        "files_checked": len(py_paths),
        "per_file_asserts": counts,
        "passed": total_asserts == 0,
    }


def validate_experiment_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate an experiment dictionary against Project ATLAS v1 schema. Returns list of errors."""
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in payload:
            errors.append(f"Missing required top-level key: {key}")

    if errors:
        return errors

    if payload["schema_version"] != SCHEMA_VERSION:
        errors.append(f"Invalid schema_version: {payload['schema_version']} != {SCHEMA_VERSION}")
    if payload["project"] != "Project ATLAS":
        errors.append(f"Invalid project: {payload['project']}")
    if payload["track"] not in VALID_TRACKS:
        errors.append(f"Invalid track: {payload['track']}")
    if payload["verdict"] not in VALID_VERDICTS:
        errors.append(f"Invalid verdict: {payload['verdict']}")
    if payload["go_nogo"] not in VALID_GO_NOGO:
        errors.append(f"Invalid go_nogo: {payload['go_nogo']}")

    if not isinstance(payload["positive_case"], Mapping) or "passed" not in payload["positive_case"]:
        errors.append("positive_case must be a mapping containing boolean 'passed'")
    elif not isinstance(payload["positive_case"]["passed"], bool):
        errors.append("positive_case['passed'] must be a bool")

    neg_controls = payload["negative_controls"]
    if not isinstance(neg_controls, list) or len(neg_controls) == 0:
        errors.append("negative_controls must be a non-empty list")
    else:
        for idx, ctrl in enumerate(neg_controls):
            if not isinstance(ctrl, Mapping):
                errors.append(f"negative_controls[{idx}] must be a mapping")
                continue
            for req_k in ("name", "description", "passed"):
                if req_k not in ctrl:
                    errors.append(f"negative_controls[{idx}] missing '{req_k}'")
            if "passed" in ctrl and not isinstance(ctrl["passed"], bool):
                errors.append(f"negative_controls[{idx}]['passed'] must be a bool")

    if not isinstance(payload["metrics"], Mapping) or len(payload["metrics"]) == 0:
        errors.append("metrics must be a non-empty mapping")

    return errors


def build_experiment_result(
    *,
    sprint: str,
    track: str,
    experiment_id: str,
    title: str,
    environment: Mapping[str, Any],
    precision: str,
    positive_case: Mapping[str, Any],
    negative_controls: list[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    notes: list[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a Project ATLAS experiment result dictionary."""
    pos_ok = bool(positive_case.get("passed", False))
    neg_ok = all(bool(c.get("passed", False)) for c in negative_controls) and len(negative_controls) > 0
    all_ok = pos_ok and neg_ok

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "project": "Project ATLAS",
        "sprint": sprint,
        "track": track,
        "experiment_id": experiment_id,
        "title": title,
        "timestamp_utc": utc_now_iso(),
        "environment": dict(environment),
        "precision": precision,
        "unifying_proposition": (
            "Future Response Separation (FRS): Even when current observables match "
            "O(z_1) = O(z_2), future response distance under finite horizon T and finite "
            "budget E separates: D_{T,E}(z_1, z_2) > 0."
        ),
        "positive_case": dict(positive_case),
        "negative_controls": [dict(c) for c in negative_controls],
        "metrics": dict(metrics),
        "verdict": "PASS" if all_ok else "FAIL",
        "go_nogo": "GO" if all_ok else "NO-GO",
        "notes": list(notes or []),
    }
    if extra:
        payload["details"] = dict(extra)

    errors = validate_experiment_payload(payload)
    if errors:
        raise ValueError("Experiment schema validation failed: " + "; ".join(errors))
    return payload


def save_experiment_json(payload: Mapping[str, Any], output_path: Path) -> Path:
    """Validate and write experiment JSON with deterministic key ordering and LF newlines."""
    errors = validate_experiment_payload(payload)
    if errors:
        raise ValueError("Cannot save invalid experiment JSON: " + "; ".join(errors))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(text, encoding="utf-8", newline="\n")
    return output_path
