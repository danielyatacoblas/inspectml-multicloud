from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from collections import defaultdict
from pathlib import Path


FEATURES = ("mean_brightness", "edge_density")


def _centroids(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    values: dict[str, list[list[float]]] = defaultdict(list)
    for row in rows:
        values[row["label"]].append([float(row[name]) for name in FEATURES])
    return {
        label: [sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(FEATURES))]
        for label, vectors in values.items()
    }


def _distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def _evidence_svg(part_id: str, label: str, confidence: float, brightness: float) -> str:
    shade = max(0, min(255, round(brightness * 255)))
    color = f"rgb({shade},{shade},{shade})"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="300" role="img" aria-label="Resultado de inspección de {html.escape(part_id)}">
<rect width="100%" height="100%" fill="#f8fafc"/><circle cx="150" cy="155" r="90" fill="{color}" stroke="#0f172a" stroke-width="8"/>
<text x="280" y="105" font-family="Arial" font-size="24" font-weight="700">{html.escape(part_id)}</text>
<text x="280" y="155" font-family="Arial" font-size="22">{html.escape(label)}</text>
<text x="280" y="200" font-family="Arial" font-size="20">confianza {confidence:.2f}</text></svg>'''


def run(input_dir: Path, output_dir: Path) -> dict[str, object]:
    with (input_dir / "training_features.csv").open(encoding="utf-8", newline="") as handle:
        training = list(csv.DictReader(handle))
    with (input_dir / "inspection_batch.csv").open(encoding="utf-8", newline="") as handle:
        batch = list(csv.DictReader(handle))
    labels = {row["label"] for row in training}
    if labels != {"good", "defect"}:
        raise ValueError("training set must contain good and defect examples")
    centroids = _centroids(training)
    predictions = []
    review_queue = []
    evidence_dir = output_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for row in batch:
        vector = [float(row[name]) for name in FEATURES]
        distances = {label: _distance(vector, centroid) for label, centroid in centroids.items()}
        ordered = sorted(distances.items(), key=lambda item: item[1])
        label, best = ordered[0]
        second = ordered[1][1]
        confidence = (second - best) / max(second + best, 1e-9)
        needs_review = confidence < 0.35
        prediction = {
            "part_id": row["part_id"],
            "prediction": label,
            "confidence": round(confidence, 4),
            "needs_review": needs_review,
            "evidence": f"evidence/{row['part_id']}.svg",
        }
        predictions.append(prediction)
        if needs_review:
            review_queue.append({**prediction, "review_status": "PENDING", "human_label": None})
        (evidence_dir / f"{row['part_id']}.svg").write_text(
            _evidence_svg(row["part_id"], label, confidence, vector[0]), encoding="utf-8"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (output_dir / "review-queue.json").write_text(json.dumps(review_queue, indent=2), encoding="utf-8")
    dataset_hash = hashlib.sha256((input_dir / "training_features.csv").read_bytes()).hexdigest()[:12]
    registry = {
        "model_version": f"centroid-{dataset_hash}",
        "dataset_version": dataset_hash,
        "algorithm": "nearest_class_centroid",
        "centroids": centroids,
        "review_threshold": 0.35,
        "feedback_destination": "review-queue.json -> next dataset version",
        "rollback_target": "manual-inspection",
    }
    (output_dir / "model-registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return {
        "project": "inspectml-multicloud",
        "status": "LOCAL_VERIFIED",
        "inspected": len(predictions),
        "automatic_decisions": len(predictions) - len(review_queue),
        "pending_human_review": len(review_queue),
        "evidence_images": len(predictions),
    }
