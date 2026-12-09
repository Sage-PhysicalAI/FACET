"""Public calibration quality records and reviewer-facing failure summaries."""

from __future__ import annotations

from typing import Any


def publication_quality(quality: dict[str, Any]) -> dict[str, Any]:
    """Keep fit provenance public while leaving matrix diagnostics in local receipts."""
    fields = (
        "passed", "policy", "silhouette_passed", "failure_reason", "error_type", "error",
        "fallback", "needs_review", "auto_init_status", "auto_init_objective",
        "method", "source_reference", "source_revision", "parameters_sha256",
    )
    result = {name: quality[name] for name in fields if name in quality}
    if not result.get("failure_reason"):
        status = result.get("auto_init_status")
        if status in {"review", "below_threshold"}:
            result["failure_reason"] = f"auto_init_{'review_band' if status == 'review' else status}"
        elif not result["passed"]:
            result["failure_reason"] = "qa_below_threshold"
    return result


def qa_report(annotation: dict[str, Any]) -> dict[str, Any]:
    """Group published episodes by failure reason, including prior-pose fallbacks."""
    covered = {episode for episodes in annotation["coverage"].values() for episode in episodes}
    by_reason: dict[str, dict[str, Any]] = {}
    for episode, quality in sorted(annotation.get("quality_by_episode", {}).items(), key=lambda item: int(item[0])):
        if int(episode) not in covered:
            continue
        reason = quality.get("failure_reason")
        if reason is None:
            continue
        bucket = by_reason.setdefault(reason, {"count": 0, "episodes": {}})
        bucket["count"] += 1
        bucket["episodes"][episode] = quality
    return {
        "schema_version": 1,
        "dataset": annotation["source_dataset"],
        "total_covered": len(covered),
        "total_below_bar": sum(bucket["count"] for bucket in by_reason.values()),
        "by_reason": dict(sorted(by_reason.items())),
    }
