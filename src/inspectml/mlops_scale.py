from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from .scale_runtime import iter_records


FEATURES = ("mean_brightness", "edge_density")


def _holdout(record_id: str) -> bool:
    return int(hashlib.sha256(record_id.encode()).hexdigest()[:8], 16) % 10 == 0


def _distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def train_partitioned(input_dir: Path, output_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0] * len(FEATURES))
    counts: dict[str, int] = defaultdict(int)
    training_rows = 0
    for record in iter_records(input_dir):
        if _holdout(str(record["record_id"])):
            continue
        label = str(record["label"])
        for index, feature in enumerate(FEATURES):
            sums[label][index] += float(record[feature])
        counts[label] += 1
        training_rows += 1
    centroids = {label: [value / counts[label] for value in values] for label, values in sums.items()}
    if set(centroids) != {"good", "defect"}:
        raise ValueError("training partition requires good and defect labels")
    holdout_rows = 0
    correct = 0
    review = 0
    for record in iter_records(input_dir):
        if not _holdout(str(record["record_id"])):
            continue
        vector = [float(record[name]) for name in FEATURES]
        ordered = sorted(((_distance(vector, centroid), label) for label, centroid in centroids.items()))
        best, prediction = ordered[0]
        second = ordered[1][0]
        confidence = (second - best) / max(second + best, 1e-12)
        correct += int(prediction == str(record["label"]))
        review += int(confidence < 0.35)
        holdout_rows += 1
    if holdout_rows == 0:
        raise ValueError("deterministic holdout is empty")
    accuracy = correct / holdout_rows
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    model = {
        "model_version": f"centroid-{manifest['dataset_sha256'][:12]}",
        "algorithm": "nearest_class_centroid",
        "dataset_sha256": manifest["dataset_sha256"],
        "features": list(FEATURES),
        "centroids": centroids,
        "training_rows": training_rows,
        "holdout_rows": holdout_rows,
        "split": "stable hash 10% holdout",
        "review_threshold": 0.35,
        "metrics": {"holdout_accuracy": round(accuracy, 6), "human_review_rate": round(review / holdout_rows, 6)},
        "promotion": "PROMOTED" if accuracy >= 0.9 else "REJECTED",
        "rollback_target": "manual-inspection",
        "memory_strategy": "streaming sufficient statistics per class",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model-registry.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    evidence = {"project": "inspectml-multicloud", "status": "LOCAL_TRAINING_VERIFIED", "rows": manifest["rows"], "elapsed_seconds": round(time.perf_counter() - started, 6), **model}
    (output_dir / "training-run.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence
