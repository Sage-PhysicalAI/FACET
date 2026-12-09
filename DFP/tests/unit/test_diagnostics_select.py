from __future__ import annotations

import pytest

from dfp.diagnostics.select import (
    episode_fk_score,
    sampled_frame_indices,
    select_episodes,
)

STAGE = "fk_consistency"


def episode(index, *slices):
    return {
        "episode_index": index,
        "stages": {STAGE: {"status": "pass", "slices": list(slices)}},
    }


def fk_slice(segment, status="pass", **arms):
    return {
        "segment": list(segment),
        "status": status,
        "metrics": {"arms": {name: value for name, value in arms.items()}},
    }


def arm(trans_max, status="pass"):
    return {"trans_l2_max": trans_max, "status": status}


def test_score_takes_the_worst_arm_across_every_slice():
    row = episode(
        1,
        fk_slice((0, 40), left=arm(0.01), right=arm(0.03)),
        fk_slice((40, 80), left=arm(0.07), right=arm(0.02)),
    )

    assert episode_fk_score(row, STAGE) == 0.07


def test_not_applicable_arms_do_not_contribute_to_the_score():
    row = episode(
        1, fk_slice((0, 40), left=arm(0.9, "not_applicable"), right=arm(0.02))
    )

    assert episode_fk_score(row, STAGE) == 0.02


def test_episode_without_any_evidence_scores_none():
    row = episode(1, fk_slice((0, 40), left=arm(0.9, "not_applicable")))

    assert episode_fk_score(row, STAGE) is None


def test_missing_stage_scores_none():
    assert episode_fk_score({"episode_index": 1, "stages": {}}, STAGE) is None


def test_selection_takes_the_worst_and_best_k():
    rows = [
        episode(index, fk_slice((0, 10), right=arm(score)))
        for index, score in enumerate([0.01, 0.05, 0.02, 0.09, 0.03])
    ]

    chosen, skipped = select_episodes(rows, STAGE, top_k=2)

    assert skipped == []
    assert {item.episode_index: item.bucket for item in chosen} == {
        3: "worst",
        1: "worst",
        0: "best",
        2: "best",
    }


def test_ties_break_on_episode_index():
    rows = [episode(index, fk_slice((0, 10), right=arm(0.04))) for index in (7, 2, 5)]

    chosen, _ = select_episodes(rows, STAGE, top_k=1)

    # Both buckets resolve to the lowest index among equal scores.
    assert [item.episode_index for item in chosen] == [2]


def test_fewer_episodes_than_two_k_returns_all_of_them():
    rows = [
        episode(index, fk_slice((0, 10), right=arm(0.01 * index))) for index in (1, 2)
    ]

    chosen, _ = select_episodes(rows, STAGE, top_k=5)

    assert [item.episode_index for item in chosen] == [1, 2]


def test_episodes_without_evidence_are_reported_as_skipped():
    rows = [
        episode(1, fk_slice((0, 10), right=arm(0.02))),
        episode(2, fk_slice((0, 10), right=arm(0.5, "not_applicable"))),
    ]

    chosen, skipped = select_episodes(rows, STAGE, top_k=1)

    assert [item.episode_index for item in chosen] == [1]
    assert skipped == [{"episode_index": 2, "reason": "no_fk_evidence"}]


def test_sampled_frames_are_mapped_onto_episode_global_indices():
    """A slice that starts late must not report its local indices as global.

    The pipeline evaluates filters per slice, so sample_indices counts from the
    slice start. Skipping this offset paints the sampled markers on the wrong
    frames whenever an upstream group trimmed the episode.
    """
    row = episode(1, fk_slice((120, 900), right=arm(0.02)))

    indices = sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)

    assert min(indices) == 120
    assert 0 not in indices
    assert max(indices) < 900


def test_sampled_frames_union_every_slice():
    row = episode(
        1,
        fk_slice((0, 10), right=arm(0.02)),
        fk_slice((50, 60), right=arm(0.02)),
    )

    indices = sampled_frame_indices(row, STAGE, frame_stride=5, max_samples=None)

    assert indices == {0, 5, 50, 55}


def test_sampled_frame_indices_raises_on_malformed_segment_shape():
    """A present-but-wrong-shaped segment is file corruption, not absence.

    dfp always writes a two-element [start, end] segment for every slice, so
    this must raise and name the episode rather than silently skip frames.
    """
    row = episode(
        1,
        {
            "segment": [120],
            "status": "pass",
            "metrics": {"arms": {"right": arm(0.02)}},
        },
    )

    with pytest.raises(ValueError, match=r"episode 1"):
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)


def test_sampled_frame_indices_raises_on_non_integer_segment_bound():
    row = episode(1, fk_slice(["abc", 100], right=arm(0.02)))

    with pytest.raises(ValueError, match=r"abc"):
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)


def test_sampled_frame_indices_raises_on_boolean_segment_bound():
    row = episode(1, fk_slice([True, 100], right=arm(0.02)))

    with pytest.raises(ValueError, match=r"episode 1"):
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)


def test_sampled_frame_indices_raises_on_nan_segment_bound():
    row = episode(1, fk_slice([float("nan"), 100], right=arm(0.02)))

    with pytest.raises(ValueError) as exc_info:
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)

    message = str(exc_info.value)
    assert "nan" in message
    assert "episode 1" in message


def test_sampled_frame_indices_raises_on_infinite_segment_bound():
    row = episode(1, fk_slice([float("inf"), 100], right=arm(0.02)))

    with pytest.raises(ValueError) as exc_info:
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)

    message = str(exc_info.value)
    assert "inf" in message
    assert "episode 1" in message


def test_sampled_frame_indices_raises_on_oversized_segment_bound():
    """A plain JSON integer outside float range must raise ValueError, not OverflowError."""
    row = episode(1, fk_slice([10**400, 100], right=arm(0.02)))

    with pytest.raises(ValueError, match=r"episode 1"):
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)


def test_sampled_frame_indices_skips_legitimately_absent_stage():
    """A failed episode with no stage entry is legitimate absence, not corruption."""
    row = {"episode_index": 1, "stages": {}}

    assert sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4) == set()


def test_sampled_frame_indices_skips_a_slice_whose_evaluation_raised():
    """A "failed" slice (evaluate() raised) contributed no evidence to the verdict.

    runner.pipeline._failure_result gives such a slice empty metrics; reporting
    its frames as "sampled" would flag frames the filter never actually looked
    at, which is exactly the divergence the docs must not claim away.
    """
    row = episode(
        1,
        fk_slice((0, 10), status="failed", right=arm(0.02)),
        fk_slice((10, 20), status="pass", right=arm(0.02)),
    )

    indices = sampled_frame_indices(row, STAGE, frame_stride=5, max_samples=None)

    assert indices == {10, 15}


def test_sampled_frame_indices_skips_a_skipped_short_slice():
    """A too-short slice was never passed to evaluate() at all.

    The pipeline records it with status "skipped_short_slice" and no metrics;
    it must not be reported as sampled either.
    """
    row = episode(
        1,
        fk_slice((0, 2), status="skipped_short_slice", right=arm(0.02)),
        fk_slice((2, 12), status="pass", right=arm(0.02)),
    )

    indices = sampled_frame_indices(row, STAGE, frame_stride=5, max_samples=None)

    assert indices == {2, 7}


def test_slices_raises_on_a_non_mapping_slice_entry():
    """A slices list entry that is not a mapping is file corruption, not absence.

    _slices previously filtered these out silently; a damaged entry must raise
    and name both the episode and the offending entry instead.
    """
    row = episode(3, fk_slice((0, 10), right=arm(0.02)), "corrupt-entry")

    with pytest.raises(ValueError) as exc_info:
        sampled_frame_indices(row, STAGE, frame_stride=3, max_samples=4)

    message = str(exc_info.value)
    assert "episode 3" in message
    assert "corrupt-entry" in message


def test_select_episodes_raises_on_missing_episode_index():
    rows = [
        {
            "stages": {
                STAGE: {
                    "status": "pass",
                    "slices": [fk_slice((0, 10), right=arm(0.02))],
                }
            }
        }
    ]

    with pytest.raises(ValueError, match=r"row 0"):
        select_episodes(rows, STAGE, top_k=1)


def test_select_episodes_raises_on_boolean_episode_index():
    row = episode(True, fk_slice((0, 10), right=arm(0.02)))

    with pytest.raises(ValueError) as exc_info:
        select_episodes([row], STAGE, top_k=1)

    message = str(exc_info.value)
    assert "True" in message
    assert "row 0" in message


def test_select_episodes_raises_on_nan_episode_index():
    row = episode(float("nan"), fk_slice((0, 10), right=arm(0.02)))

    with pytest.raises(ValueError) as exc_info:
        select_episodes([row], STAGE, top_k=1)

    message = str(exc_info.value)
    assert "nan" in message
    assert "row 0" in message


def test_select_episodes_raises_on_infinite_episode_index():
    row = episode(float("inf"), fk_slice((0, 10), right=arm(0.02)))

    with pytest.raises(ValueError) as exc_info:
        select_episodes([row], STAGE, top_k=1)

    message = str(exc_info.value)
    assert "inf" in message
    assert "row 0" in message


def test_select_episodes_raises_on_oversized_episode_index():
    """A plain JSON integer outside float range must raise ValueError, not OverflowError.

    json.loads parses an out-of-range integer literal into an unbounded
    Python int, which math.isfinite cannot convert to float without raising.
    """
    row = episode(10**400, fk_slice((0, 10), right=arm(0.02)))

    with pytest.raises(ValueError, match=r"row 0"):
        select_episodes([row], STAGE, top_k=1)


def test_select_episodes_skips_legitimately_failed_episode_without_raising():
    """A failed episode with no stage entry still gets skipped, not raised.

    This is the control proving corruption and legitimate absence get opposite
    treatment: a missing stage is normal (an episode can fail before reaching
    this stage), while a malformed episode_index or segment is not.
    """
    rows = [
        episode(1, fk_slice((0, 10), right=arm(0.02))),
        {"episode_index": 2, "stages": {}},
    ]

    chosen, skipped = select_episodes(rows, STAGE, top_k=1)

    assert [item.episode_index for item in chosen] == [1]
    assert skipped == [{"episode_index": 2, "reason": "no_fk_evidence"}]
