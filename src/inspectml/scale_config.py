from __future__ import annotations

import hashlib
import math
import random
from datetime import UTC, date, datetime, timedelta


PROJECT = 'inspectml-multicloud'
BULK_ENDPOINT = '/v1/inspections/bulk'
REQUIRED_FIELDS = ('record_id', 'part_id', 'captured_at', 'mean_brightness', 'edge_density', 'label')
CATEGORY_FIELD = 'label'
NUMERIC_FIELDS = ('mean_brightness', 'edge_density')


def stable_id(project: str, seed: int, index: int) -> str:
    return hashlib.sha256(f"{project}:{seed}:{index}".encode()).hexdigest()[:24]


def stable_rng(seed: int, index: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))

def generate_record(index: int, seed: int) -> dict[str, object]:
    rng = stable_rng(seed, index)
    label = "defect" if index % 5 == 0 else "good"
    brightness_center, edge_center = ((0.36, 0.72) if label == "defect" else (0.72, 0.24))
    captured = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(milliseconds=index * 250)
    return {"record_id": stable_id(PROJECT, seed, index), "part_id": f"part-{index:012d}", "captured_at": captured.isoformat(), "mean_brightness": round(min(1, max(0, rng.gauss(brightness_center, 0.1))), 5), "edge_density": round(min(1, max(0, rng.gauss(edge_center, 0.1))), 5), "label": label}

