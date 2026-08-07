import json
from pathlib import Path

from inspectml.pipeline import run


def test_uncertain_parts_enter_human_review_and_all_have_evidence(tmp_path: Path) -> None:
    result = run(Path("data/sample"), tmp_path)
    predictions = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    queue = json.loads((tmp_path / "review-queue.json").read_text(encoding="utf-8"))
    registry = json.loads((tmp_path / "model-registry.json").read_text(encoding="utf-8"))
    assert result["inspected"] == 3
    assert result["pending_human_review"] == 1
    assert queue[0]["review_status"] == "PENDING"
    assert queue[0]["human_label"] is None
    assert all((tmp_path / item["evidence"]).exists() for item in predictions)
    assert registry["feedback_destination"]
    assert registry["rollback_target"] == "manual-inspection"
