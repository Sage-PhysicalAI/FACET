"""Public calibration quality summaries retain explicit fallback provenance."""

from typing import Any

import pytest

from dap.annotations.robot_camera_calibration.quality import publication_quality, qa_report


@pytest.mark.parametrize("quality, reason", [
    ({"passed": True}, None),
    ({"passed": False}, "qa_below_threshold"),
    ({"passed": True, "auto_init_status": "review"}, "auto_init_review_band"),
    ({"passed": False, "auto_init_status": "below_threshold"}, "auto_init_below_threshold"),
    ({"passed": False, "auto_init_status": "review", "failure_reason": "insufficient_arm_foreground"},
     "insufficient_arm_foreground"),
])
def test_publication_quality_reason_precedence(quality: dict[str, Any], reason: str | None) -> None:
    """Explicit execution failures take precedence over initialization and final QA."""
    quality["pose_validation"] = {"matrix": "local only"}
    report = publication_quality(quality)
    assert report.get("failure_reason") == reason
    assert "pose_validation" not in report
    assert "pose_validation" in quality


def test_qa_report_deduplicates_coverage_and_ignores_unpublished_episodes() -> None:
    """Review counts reflect unique published episodes even with multiple features."""
    failed = publication_quality({"passed": False, "fallback": "source_camera_prior"})
    report = qa_report({"source_dataset": "fixture", "coverage": {"head": [0, 1], "other": [1]},
                        "quality_by_episode": {"0": {"passed": True}, "1": failed, "2": failed}})
    assert report["total_covered"] == 2
    assert report["total_below_bar"] == 1
    assert report["by_reason"] == {"qa_below_threshold": {"count": 1, "episodes": {"1": failed}}}


def test_qa_report_does_not_invent_historical_measurements() -> None:
    """Old accepted episodes lacking quality detail remain covered without invented QA."""
    report = qa_report({"source_dataset": "fixture", "coverage": {"head": [0]}})
    assert report["total_covered"] == 1
    assert report["total_below_bar"] == 0
    assert report["by_reason"] == {}
