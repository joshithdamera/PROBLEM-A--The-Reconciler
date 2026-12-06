"""Guards that keep training and diagnostics on the DEV split only."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOCKED_IDS_PATH = ROOT / "locked_holdout_ids.txt"


def locked_holdout_ids() -> set[str]:
    if not LOCKED_IDS_PATH.exists():
        raise RuntimeError(f"missing locked holdout manifest: {LOCKED_IDS_PATH}")
    return {
        line.strip()
        for line in LOCKED_IDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def assert_dev_key(path: Path, purpose: str = "training") -> None:
    """Reject a key containing any locked A ID before a consumer uses it."""
    resolved = path.resolve()
    if resolved == LOCKED_IDS_PATH.resolve() or resolved.name == "evaluation_split.csv":
        raise PermissionError(f"{purpose} code may not read locked holdout IDs: {path}")
    holdout = locked_holdout_ids()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "a_record_id" not in reader.fieldnames:
            raise ValueError(f"{path} is not an A/B key file")
        ids = {row.get("a_record_id", "").strip() for row in reader if row.get("a_record_id", "").strip()}
    overlap = sorted(ids & holdout)
    if overlap:
        preview = ", ".join(overlap[:3])
        raise PermissionError(
            f"{purpose} code cannot consume {path}: {len(overlap)} locked holdout A IDs overlap ({preview})"
        )
