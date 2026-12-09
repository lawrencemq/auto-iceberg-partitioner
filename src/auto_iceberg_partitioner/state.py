"""Optional persistent state for feedback re-ranking (Stage 3/7) and hysteresis.

The paper runs as a continuous loop; a library is usually called one-shot. Pass a
:class:`FeedbackStore` to get the paper's learning behaviour across runs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class FeedbackStore:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    def _table(self, table_uuid: str) -> dict:
        return self.data.setdefault(table_uuid, {"corrections": {}, "verified_runs": 0, "changes": 0})

    def correction(self, table_uuid: str, layout_key: str) -> float | None:
        """Per-scan correction factor delta_K from earlier verifications, if any."""
        entry = self.data.get(table_uuid, {}).get("corrections", {}).get(layout_key)
        return None if entry is None else float(entry["delta"])

    def record(self, table_uuid: str, layout_key: str, estimated: float, verified: float, num_scans: int) -> float:
        """Eq. 6: delta_K = (B_verified - B_estimated) / |Q|, clamped to [-1, 1]."""
        delta = (verified - estimated) / max(num_scans, 1)
        delta = max(-1.0, min(1.0, delta))
        self._table(table_uuid)["corrections"][layout_key] = {
            "delta": delta,
            "estimated": estimated,
            "verified": verified,
            "scans": num_scans,
            "at": time.time(),
        }
        return delta

    def mark_verified(self, table_uuid: str) -> None:
        self._table(table_uuid)["verified_runs"] += 1

    def verified_before(self, table_uuid: str) -> bool:
        return self.data.get(table_uuid, {}).get("verified_runs", 0) > 0

    def record_change(self, table_uuid: str) -> None:
        """Call after applying a recommendation, to raise the hysteresis bar."""
        self._table(table_uuid)["changes"] += 1

    def changes(self, table_uuid: str) -> int:
        return int(self.data.get(table_uuid, {}).get("changes", 0))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True))
        tmp.replace(self.path)
