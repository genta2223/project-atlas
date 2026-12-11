"""Pre-execution prediction registry and post-execution anomaly registry utilities for Pure Discovery Phase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from common.experiment_schema import utc_now_iso


VALID_DISCOVERY_STATUSES = (
    "UNEXPECTED_ANOMALY",
    "REPRODUCED_ANOMALY",
    "METRIC_BLINDNESS_CONFIRMED",
    "RANKING_REVERSAL_CONFIRMED",
    "BOUNDARY_PHASE_SHIFT",
    "THEORY_DEVIATION",
    "EXPLAINED_BY_EXISTING_THEORY",
)


def write_jsonl_records(path: Path, records: list[Mapping[str, Any]], append: bool = True) -> Path:
    """Write or append structured JSONL records deterministically with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    existing_lines: list[str] = []

    if append and path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_id = str(obj.get("id", ""))
            existing_ids.add(rec_id)
            existing_lines.append(line)

    # Replace matching IDs cleanly so re-running a discovery script stays idempotent
    id_to_line = {}
    ordered_ids: list[str] = []
    for line in existing_lines:
        obj = json.loads(line)
        rid = str(obj.get("id", ""))
        id_to_line[rid] = line
        ordered_ids.append(rid)

    for rec in records:
        rid = str(rec["id"])
        serialized = json.dumps(dict(rec), ensure_ascii=False)
        if rid not in id_to_line:
            ordered_ids.append(rid)
        id_to_line[rid] = serialized

    final_text = "\n".join(id_to_line[rid] for rid in ordered_ids) + "\n"
    path.write_text(final_text, encoding="utf-8", newline="\n")
    return path


def make_anomaly_entry(
    *,
    anomaly_id: str,
    experiment_id: str,
    discovery_status: str,
    title: str,
    predicted_behavior: str,
    observed_behavior: str,
    quantitative_witness: Mapping[str, Any],
    implication_for_frg_or_gamma: str,
) -> dict[str, Any]:
    """Create a validated anomaly registry dictionary."""
    if discovery_status not in VALID_DISCOVERY_STATUSES:
        raise ValueError(f"Invalid discovery_status: {discovery_status}")
    return {
        "id": anomaly_id,
        "timestamp_utc": utc_now_iso(),
        "experiment_id": experiment_id,
        "discovery_status": discovery_status,
        "title": title,
        "predicted_behavior": predicted_behavior,
        "observed_behavior": observed_behavior,
        "quantitative_witness": dict(quantitative_witness),
        "implication_for_frg_or_gamma": implication_for_frg_or_gamma,
    }
