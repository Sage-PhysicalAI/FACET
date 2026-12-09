"""Pick representative episodes and map the filter's sampled frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..filters.fk_consistency import sample_indices
from ..utils.validation import is_finite_number


@dataclass(frozen=True)
class Selection:
    """One episode chosen for rendering, with why it was chosen."""

    episode_index: int
    bucket: str
    score: float | None


def _slices(row: Mapping[str, Any], stage: str) -> list[Mapping[str, Any]]:
    """Return this stage's slice audit entries, raising on a damaged one.

    A missing stages/stage/slices structure is legitimate absence (the stage
    can be legitimately skipped, e.g. upstream_failed/upstream_filtered), so
    those cases return []. But once a slices list exists, dfp always writes
    every entry in it as a mapping; a non-Mapping entry there is never
    legitimate absence, it is file corruption, and _corrupt_segment_error
    below already raises on exactly this class of damage two functions away
    -- silently filtering it out here instead would just move the discard one
    level earlier.
    """
    stages = row.get("stages")
    if not isinstance(stages, Mapping):
        return []
    result = stages.get(stage)
    if not isinstance(result, Mapping):
        return []
    entries = result.get("slices")
    episode_index = row.get("episode_index")
    out: list[Mapping[str, Any]] = []
    for entry in entries or []:
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"episode {episode_index}: corrupt slice entry {entry!r} in "
                "episodes.jsonl (expected a mapping)"
            )
        out.append(entry)
    return out


def episode_fk_score(row: Mapping[str, Any], stage: str) -> float | None:
    """Worst translation error over every slice and every arm with evidence.

    Arms without evidence carry stale or absent numbers, so they must not decide
    which episodes look worst.
    """
    worst: float | None = None
    for entry in _slices(row, stage):
        metrics = entry.get("metrics")
        arms = metrics.get("arms") if isinstance(metrics, Mapping) else None
        if not isinstance(arms, Mapping):
            continue
        for arm in arms.values():
            if not isinstance(arm, Mapping):
                continue
            if arm.get("status") == "not_applicable":
                continue
            value = arm.get("trans_l2_max")
            if not is_finite_number(value):
                continue
            number = float(value)
            worst = number if worst is None else max(worst, number)
    return worst


def _episode_index(row: Mapping[str, Any], position: int) -> int:
    """Read episode_index, raising on a damaged row rather than a bare KeyError.

    dfp always writes an integer episode_index for every row; one missing or
    unusable means episodes.jsonl itself is corrupt (mirroring how
    aggregate.py refuses on a hash mismatch instead of continuing quietly),
    so this raises rather than silently dropping the row.
    """
    value = row.get("episode_index")
    if not is_finite_number(value):
        raise ValueError(
            f"row {position} in episodes.jsonl: missing or invalid "
            f"episode_index {value!r}"
        )
    return int(value)


def select_episodes(
    rows: Sequence[Mapping[str, Any]], stage: str, top_k: int
) -> tuple[list[Selection], list[dict]]:
    """Return (chosen, skipped): the worst K and best K episodes by score."""
    scored: list[tuple[float, int]] = []
    skipped: list[dict] = []
    for position, row in enumerate(rows):
        index = _episode_index(row, position)
        score = episode_fk_score(row, stage)
        if score is None:
            skipped.append({"episode_index": index, "reason": "no_fk_evidence"})
        else:
            scored.append((score, index))
    worst = sorted(scored, key=lambda item: (-item[0], item[1]))[:top_k]
    best = sorted(scored, key=lambda item: (item[0], item[1]))[:top_k]
    chosen: dict[int, Selection] = {}
    for score, index in worst:
        chosen[index] = Selection(index, "worst", score)
    for score, index in best:
        chosen.setdefault(index, Selection(index, "best", score))
    return [chosen[index] for index in sorted(chosen)], skipped


# Slice statuses that come from an actual filt.evaluate() call. A slice can
# also carry "failed" (evaluate raised; runner.pipeline._failure_result gives
# it empty metrics, so it contributed no evidence) or "skipped_short_slice"
# (the pipeline never called evaluate() at all -- the slice was too short).
# Frames from either are not frames the verdict was computed from, so they
# must not be reported as sampled.
_EVALUATED_SLICE_STATUSES = frozenset({"pass", "filter", "not_applicable"})


def _corrupt_segment_error(episode_index: Any, segment: Any) -> ValueError:
    return ValueError(
        f"episode {episode_index}: corrupt slice segment {segment!r} in "
        "episodes.jsonl (expected a [start, end] integer pair)"
    )


def sampled_frame_indices(
    row: Mapping[str, Any], stage: str, frame_stride: int, max_samples: int | None
) -> set[int]:
    """Episode-global frame indices sample_indices would pick from an evaluated slice.

    The pipeline evaluates a filter once per slice, so sample_indices counts
    from each slice's own start; the slice offset turns those into the frame
    numbers the rendered video is indexed by.

    This is NOT the set of frames that decided the stage's pass/filter
    verdict: a slice can be flagged "sampled" here while a per-frame reason
    inside it (fk_consistency's invalid_samples, when
    filter_on_invalid_samples is false) meant that particular frame was
    excluded from the decision -- episodes.jsonl does not record per-frame
    validity, so that divergence cannot be recovered here. Slices that never
    reached evaluation at all ("failed" or "skipped_short_slice") are skipped
    below, which does remove the other two divergences: a raised evaluation
    contributes no evidence, and a too-short slice was never evaluated.

    A slice that reaches this point already has a segment field (dfp always
    writes one), so a segment that is present but not a well-formed integer
    pair means episodes.jsonl is damaged; this raises rather than silently
    dropping frames, mirroring how aggregate.py refuses on a damaged result
    file instead of continuing quietly.
    """
    episode_index = row.get("episode_index")
    out: set[int] = set()
    for entry in _slices(row, stage):
        if entry.get("status") not in _EVALUATED_SLICE_STATUSES:
            continue
        segment = entry.get("segment")
        if not isinstance(segment, (list, tuple)) or len(segment) != 2:
            raise _corrupt_segment_error(episode_index, segment)
        bounds = []
        for value in segment:
            if not is_finite_number(value):
                raise _corrupt_segment_error(episode_index, segment)
            bounds.append(int(value))
        start, end = bounds
        if end <= start:
            continue
        for local in sample_indices(end - start, frame_stride, max_samples):
            out.add(start + int(local))
    return out
