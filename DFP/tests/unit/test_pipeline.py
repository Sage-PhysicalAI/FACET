import numpy as np
import pytest

from dfp.filters.base import BaseFilter, StageResult, StageStatus
from dfp.lerobot.signals import SignalSpec, derive_layout
from dfp.runner.pipeline import RuntimeGroup, evaluate_episode


def _episode(T=50):
    from dfp.lerobot.reader import Episode

    x = np.zeros((T, 1))
    return Episode(
        index=7,
        length=T,
        raw={"state": x.copy()},
        signals={"state": x},
        finite_mask={"state": np.isfinite(x)},
        valid_dims={"state": np.ones(1, bool)},
        dim_names={"state": ["j0"]},
        roles={"state": ["joint"]},
        preprocess_metrics={"signals": {}},
        fps=30.0,
    )


def _slice_context():
    spec = SignalSpec(source_key="observation.state")
    return {"state": spec}, {"state": derive_layout(spec, ["j0"])}


def _joint_context():
    spec = SignalSpec(source_key="observation.state", roles=["joint"])
    return {"state": spec}, {"state": derive_layout(spec, ["j0"])}


class Stub(BaseFilter):
    unit = "frame"

    def __init__(self, name, result):
        super().__init__(name, {"not_applicable_policy": "keep"})
        self._result = result

    def evaluate(self, episode):
        return self._result


def _stub(name, status, segs, policy="keep"):
    f = Stub(name, StageResult(status, segs, {}))
    f.config["not_applicable_policy"] = policy
    return f


class RelativeKeep(BaseFilter):
    unit = "frame"

    def __init__(self, name, side):
        super().__init__(name, {"not_applicable_policy": "keep"})
        self.side = side

    def evaluate(self, episode):
        middle = episode.length // 2
        segment = [0, middle] if self.side == "prefix" else [middle, episode.length]
        return StageResult(StageStatus.PASS, [segment], {})


def _groups(*items):
    return [RuntimeGroup(name, stages) for name, stages in items]


def _evaluate_single(episode, stages):
    specs, layouts = _slice_context()
    return evaluate_episode(
        episode,
        _groups(("default", stages)),
        specs,
        layouts,
        min_slice_frames=1,
    )


def test_merge_intersection():
    stages = {
        "a": _stub("a", StageStatus.PASS, [[0, 30]]),
        "b": _stub("b", StageStatus.PASS, [[10, 50]]),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "kept"
    assert out.keep_segments == [[10, 30]]


def test_any_filter_wins_and_all_stages_still_run():
    calls = []

    class Recording(Stub):
        def evaluate(self, episode):
            calls.append(self.stage_name)
            return super().evaluate(episode)

    stages = {
        "a": Recording("a", StageResult(StageStatus.FILTER, [], {})),
        "b": Recording("b", StageResult(StageStatus.PASS, [[0, 50]], {})),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "filtered" and out.keep_segments == []
    assert set(calls) == {"a", "b"}


def test_failed_beats_filter():
    stages = {
        "a": _stub("a", StageStatus.FILTER, []),
        "b": Stub("b", StageResult(StageStatus.FAILED, [], {}, error="x")),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "failed" and out.error


def test_na_policy_keep_neutral():
    stages = {
        "a": _stub("a", StageStatus.NOT_APPLICABLE, [[0, 50]], policy="keep"),
        "b": _stub("b", StageStatus.PASS, [[5, 45]]),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "kept" and out.keep_segments == [[5, 45]]


def test_na_policy_filter():
    stages = {"a": _stub("a", StageStatus.NOT_APPLICABLE, [[0, 50]], policy="filter")}
    out = _evaluate_single(_episode(), stages)
    assert out.status == "filtered"


def test_empty_intersection_filtered():
    stages = {
        "a": _stub("a", StageStatus.PASS, [[0, 10]]),
        "b": _stub("b", StageStatus.PASS, [[20, 50]]),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "filtered" and out.keep_segments == []


class EpisodeStub(Stub):
    unit = "episode"


def test_episode_level_stage_status_only():
    stages = {
        "a": EpisodeStub("a", StageResult(StageStatus.PASS, None, {})),
        "b": _stub("b", StageStatus.PASS, [[0, 40]]),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "kept" and out.keep_segments == [[0, 40]]


def test_stage_order_irrelevant():
    def build(order):
        return {
            name: _stub(name, StageStatus.PASS, [[5, 45]] if name == "a" else [[0, 40]])
            for name in order
        }

    o1 = _evaluate_single(_episode(), build(["a", "b"]))
    o2 = _evaluate_single(_episode(), build(["b", "a"]))
    assert o1.keep_segments == o2.keep_segments
    assert sorted(o1.stages) == sorted(o2.stages)


def test_stage_exception_isolated_others_still_run():
    # One failing stage does not prevent other stages from recording metrics.
    class Boom(Stub):
        def evaluate(self, episode):
            raise RuntimeError("kaboom")

    stages = {
        "boom": Boom("boom", None),
        "ok": _stub("ok", StageStatus.PASS, [[0, 50]]),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "failed" and "kaboom" in out.error
    assert out.stages["ok"]["status"] == "pass"


def test_all_stage_errors_are_preserved_in_stable_order():
    class Boom(Stub):
        def evaluate(self, episode):
            raise RuntimeError(f"{self.stage_name} exploded")

    stages = {
        "zeta": Boom("zeta", None),
        "alpha": Stub(
            "alpha", StageResult(StageStatus.FAILED, [], {}, error="bad result")
        ),
    }
    out = _evaluate_single(_episode(), stages)
    assert out.status == "failed"
    assert out.errors == [
        {
            "group": "default",
            "stage": "alpha",
            "segment": [0, 50],
            "error": "bad result",
        },
        {
            "group": "default",
            "stage": "zeta",
            "segment": [0, 50],
            "error": "RuntimeError: zeta exploded",
        },
    ]
    assert out.error == (
        "default/alpha [0, 50]: bad result; "
        "default/zeta [0, 50]: RuntimeError: zeta exploded"
    )
    assert out.stages["alpha"]["error"] == "bad result"
    assert out.stages["zeta"]["error"] == "RuntimeError: zeta exploded"


def test_invalid_event_fails_only_its_stage_and_other_stage_runs():
    calls = []

    class Recording(Stub):
        def evaluate(self, episode):
            calls.append(self.stage_name)
            return self._result

    bad_event = {
        "episode_index": 7,
        "frame_index": 50,
        "stage": "bad",
        "signal": "state",
        "dim": 0,
        "event_type": "flag",
    }
    stages = {
        "bad": Recording(
            "bad",
            StageResult(
                StageStatus.PASS,
                [[0, 50]],
                {},
                events=[bad_event],
            ),
        ),
        "ok": Recording(
            "ok",
            StageResult(StageStatus.PASS, [[0, 50]], {}),
        ),
    }
    outcome = _evaluate_single(_episode(), stages)
    assert outcome.status == "failed"
    assert calls == ["bad", "ok"]
    assert outcome.stages["ok"]["status"] == "pass"


def test_group_order_is_semantic_but_stage_mapping_order_is_not():
    episode = _episode(T=10)
    specs, layouts = _slice_context()
    prefix_then_suffix = _groups(
        ("prefix", {"prefix": RelativeKeep("prefix", "prefix")}),
        ("suffix", {"suffix": RelativeKeep("suffix", "suffix")}),
    )
    suffix_then_prefix = _groups(
        ("suffix", {"suffix": RelativeKeep("suffix", "suffix")}),
        ("prefix", {"prefix": RelativeKeep("prefix", "prefix")}),
    )
    first = evaluate_episode(
        episode,
        prefix_then_suffix,
        specs,
        layouts,
        min_slice_frames=1,
    )
    second = evaluate_episode(
        episode,
        suffix_then_prefix,
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert first.keep_segments == [[2, 5]]
    assert second.keep_segments == [[5, 7]]

    same_group_a = _groups(
        (
            "same",
            {
                "prefix": RelativeKeep("prefix", "prefix"),
                "suffix": RelativeKeep("suffix", "suffix"),
            },
        )
    )
    same_group_b = _groups(
        (
            "same",
            {
                "suffix": RelativeKeep("suffix", "suffix"),
                "prefix": RelativeKeep("prefix", "prefix"),
            },
        )
    )
    out_a = evaluate_episode(episode, same_group_a, specs, layouts, min_slice_frames=1)
    out_b = evaluate_episode(episode, same_group_b, specs, layouts, min_slice_frames=1)
    assert out_a.keep_segments == out_b.keep_segments == []
    assert out_a.stages == out_b.stages


def test_group_builds_slices_once_and_stages_share_instances(monkeypatch):
    import dfp.runner.pipeline as module

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    seen = []
    original = module.make_slice

    def recording(parent, start, end, slice_specs, slice_layouts):
        value = original(parent, start, end, slice_specs, slice_layouts)
        seen.append((start, end, id(value)))
        return value

    monkeypatch.setattr(module, "make_slice", recording)
    groups = _groups(
        (
            "quality",
            {
                "a": _stub("a", StageStatus.PASS, [[0, 10]]),
                "b": _stub("b", StageStatus.PASS, [[0, 10]]),
            },
        )
    )
    evaluate_episode(episode, groups, specs, layouts, min_slice_frames=1)
    assert seen == [(0, 10, id(episode))]


def test_keep_segments_and_events_map_to_original_coordinates_without_mutation():
    episode = _episode(T=10)
    specs, layouts = _slice_context()
    source_event = {
        "episode_index": 7,
        "frame_index": 1,
        "stage": "eventful",
        "signal": "state",
        "dim": 0,
        "event_type": "flag",
    }

    class Eventful(Stub):
        def evaluate(self, current):
            return StageResult(
                StageStatus.PASS,
                [[1, current.length]],
                {},
                events=[source_event],
            )

    groups = _groups(
        ("trim", {"suffix": RelativeKeep("suffix", "suffix")}),
        (
            "quality",
            {
                "eventful": Eventful(
                    "eventful",
                    StageResult(StageStatus.PASS, [[0, 1]], {}),
                )
            },
        ),
    )
    outcome = evaluate_episode(episode, groups, specs, layouts, min_slice_frames=1)
    assert outcome.keep_segments == [[6, 10]]
    assert outcome.events[0]["frame_index"] == 6
    assert source_event["frame_index"] == 1


def test_failed_group_beats_filter_and_skips_later_groups():
    calls = []

    class Boom(Stub):
        def evaluate(self, episode):
            calls.append(self.stage_name)
            raise RuntimeError("kaboom")

    class Recording(Stub):
        def evaluate(self, episode):
            calls.append(self.stage_name)
            return self._result

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    groups = _groups(
        (
            "broken",
            {
                "boom": Boom("boom", None),
                "filter": Recording(
                    "filter",
                    StageResult(StageStatus.FILTER, [], {}),
                ),
                "ok": Recording(
                    "ok",
                    StageResult(StageStatus.PASS, [[0, 10]], {}),
                ),
            },
        ),
        (
            "later",
            {
                "late": Recording(
                    "late",
                    StageResult(StageStatus.PASS, [[0, 10]], {}),
                )
            },
        ),
    )
    outcome = evaluate_episode(episode, groups, specs, layouts, min_slice_frames=1)
    assert outcome.status == "failed"
    assert calls == ["boom", "filter", "ok"]
    assert outcome.groups == [
        {"group": "broken", "status": "failed", "segments_after": None},
        {
            "group": "later",
            "status": "skipped",
            "reason": "upstream_failed",
            "segments_after": None,
        },
    ]
    assert outcome.stages["late"] == {
        "status": "skipped",
        "reason": "upstream_failed",
    }


def test_short_slices_are_preserved_and_audited_without_calls():
    calls = []

    class Counting(Stub):
        def evaluate(self, episode):
            calls.append(episode.length)
            return self._result

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    groups = _groups(
        (
            "split",
            {
                "split": _stub(
                    "split",
                    StageStatus.PASS,
                    [[0, 2], [8, 10]],
                )
            },
        ),
        (
            "quality",
            {
                "counter": Counting(
                    "counter",
                    StageResult(StageStatus.PASS, [[0, 1]], {}),
                )
            },
        ),
    )
    outcome = evaluate_episode(episode, groups, specs, layouts, min_slice_frames=3)
    assert calls == []
    assert outcome.keep_segments == [[0, 2], [8, 10]]
    assert outcome.stages["counter"] == {
        "status": "pass",
        "slices": [
            {
                "segment": [0, 2],
                "status": "skipped_short_slice",
                "effective_status": "pass",
            },
            {
                "segment": [8, 10],
                "status": "skipped_short_slice",
                "effective_status": "pass",
            },
        ],
    }


def test_slice_raw_na_records_policy_resolved_status():
    episode = _episode(T=10)
    specs, layouts = _slice_context()
    keep = evaluate_episode(
        episode,
        _groups(
            (
                "quality",
                {
                    "na": _stub(
                        "na",
                        StageStatus.NOT_APPLICABLE,
                        [[0, 10]],
                        policy="keep",
                    )
                },
            )
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert keep.status == "kept"
    assert keep.stages["na"]["status"] == "pass"
    assert keep.stages["na"]["slices"][0]["status"] == "not_applicable"
    assert keep.stages["na"]["slices"][0]["effective_status"] == "pass"

    reject = evaluate_episode(
        episode,
        _groups(
            (
                "quality",
                {
                    "na": _stub(
                        "na",
                        StageStatus.NOT_APPLICABLE,
                        [[0, 10]],
                        policy="filter",
                    )
                },
            )
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert reject.status == "filtered"
    assert reject.stages["na"]["status"] == "filter"
    assert reject.groups[0]["segments_after"] == []


def test_episode_filter_on_one_slice_discards_whole_episode_after_all_slices_run():
    calls = []

    class ConditionalEpisode(BaseFilter):
        unit = "episode"

        def __init__(self):
            super().__init__("episode_gate", {"not_applicable_policy": "keep"})

        def evaluate(self, episode):
            calls.append(episode.length)
            status = StageStatus.FILTER if episode.length == 3 else StageStatus.PASS
            return StageResult(status, None, {})

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    outcome = evaluate_episode(
        episode,
        _groups(
            (
                "split",
                {
                    "split": _stub(
                        "split",
                        StageStatus.PASS,
                        [[0, 3], [5, 10]],
                    )
                },
            ),
            ("gate", {"episode_gate": ConditionalEpisode()}),
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert calls == [3, 5]
    assert outcome.status == "filtered"
    assert outcome.stages["episode_gate"]["status"] == "filter"


def test_invalid_local_event_becomes_failed_slice():
    class InvalidEvent(Stub):
        def evaluate(self, episode):
            return StageResult(
                StageStatus.PASS,
                [[0, episode.length]],
                {},
                events=[
                    {
                        "episode_index": 7,
                        "frame_index": episode.length,
                        "stage": "invalid",
                        "signal": "state",
                        "dim": 0,
                        "event_type": "flag",
                    }
                ],
            )

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    outcome = evaluate_episode(
        episode,
        _groups(
            (
                "quality",
                {
                    "invalid": InvalidEvent("invalid", None),
                    "ok": _stub("ok", StageStatus.PASS, [[0, 10]]),
                },
            )
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert outcome.status == "failed"
    assert outcome.stages["invalid"]["status"] == "failed"
    assert outcome.stages["ok"]["status"] == "pass"


def test_errors_are_ordered_by_group_stage_and_slice_start():
    class BoomEverySlice(Stub):
        def evaluate(self, episode):
            raise RuntimeError(f"{self.stage_name}/{episode.length}")

    episode = _episode(T=10)
    specs, layouts = _slice_context()
    outcome = evaluate_episode(
        episode,
        _groups(
            (
                "split",
                {
                    "split": _stub(
                        "split",
                        StageStatus.PASS,
                        [[0, 3], [5, 10]],
                    )
                },
            ),
            (
                "broken",
                {
                    "zeta": BoomEverySlice("zeta", None),
                    "alpha": BoomEverySlice("alpha", None),
                },
            ),
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert [
        (item["group"], item["stage"], item["segment"]) for item in outcome.errors
    ] == [
        ("broken", "alpha", [0, 3]),
        ("broken", "alpha", [5, 10]),
        ("broken", "zeta", [0, 3]),
        ("broken", "zeta", [5, 10]),
    ]
    assert outcome.errors[0] == {
        "group": "broken",
        "stage": "alpha",
        "segment": [0, 3],
        "error": "RuntimeError: alpha/3",
    }
    assert outcome.error.startswith("broken/alpha [0, 3]: RuntimeError: alpha/3")


def test_motionless_slice_metrics_get_pipeline_default_preprocessing():
    from dfp.filters.motionless import MotionlessTrimFilter

    config = {
        "inputs": {"score": ["state"]},
        "static_abs_floor": 1e-8,
        "abs_floor": 1e-6,
        "frac": 0.15,
        "floor": 0.03,
        "ceiling": 0.30,
        "min_range": 0.12,
        "min_high": 0.20,
        "min_active_run": 3,
        "pre_roll": 2,
        "post_roll": 2,
        "min_trim_frames": 8,
        "min_kept_frames": 3,
        "drop_all_static": False,
        "drop_too_short_after_trim": False,
        "not_applicable_policy": "keep",
    }
    episode = _episode(T=10)
    specs, layouts = _slice_context()
    outcome = evaluate_episode(
        episode,
        _groups(
            (
                "trim",
                {"motionless": MotionlessTrimFilter("motionless", config)},
            )
        ),
        specs,
        layouts,
        min_slice_frames=1,
    )
    metrics = outcome.stages["motionless"]["slices"][0]["metrics"]
    assert metrics["preprocessing"] == {"interpolation": "none"}


def test_default_motionless_stage_trims_head_tail_and_static_spans():
    """One Motionless stage with its defaults removes the interior pause too."""
    from dataclasses import asdict

    from dfp.filters.motionless import MotionlessSchema, MotionlessTrimFilter
    from tests.unit import test_motionless as motion

    filt = MotionlessTrimFilter(
        "motionless",
        dict(asdict(MotionlessSchema()), inputs={"score": ["state"], "diagnostic": []}),
    )
    # still 80 | moving 80 | still 120 | moving 60 | still 80 frames at 30 fps
    x = motion._block_signal(0.02, *motion.BLOCKS)[:, None]
    episode = motion._episode({"state": x})
    specs, layouts = _joint_context()
    outcome = evaluate_episode(
        episode,
        _groups(("trim", {"motionless": filt})),
        specs,
        layouts,
        min_slice_frames=1,
    )
    assert outcome.status == "kept"
    assert outcome.keep_segments == [[77, 162], [277, 342]]
    assert sorted(
        (e["stage"], e["event_type"], e["frame_index"], e["length"])
        for e in outcome.events
    ) == [
        ("motionless", "motionless_full_static_span", 162, 115),
        ("motionless", "motionless_trim_head", 0, 77),
        ("motionless", "motionless_trim_tail", 342, 78),
    ]
    row = outcome.stages["motionless"]
    assert row["status"] == "pass"
    metrics = row["slices"][0]["metrics"]
    assert metrics["scope"] == "full_episode"
    assert metrics["static_spans"]["interval"] == [77, 342]
    assert metrics["static_spans"]["rejected_segments"] == [[162, 277]]


@pytest.mark.parametrize("scope", ["reader", "episode"])
def test_work_item_failures_have_complete_skipped_audit(monkeypatch, scope):
    from types import SimpleNamespace

    import dfp.runner.pipeline as module
    from dfp.lerobot.reader import EpisodeReadError

    row = SimpleNamespace(
        episode_index=7,
        length=10,
        dataset_from_index=0,
        dataset_to_index=10,
    )
    item = SimpleNamespace(
        relpath="data/chunk-000/file-000.parquet",
        episode_rows=[row],
    )
    groups = _groups(
        ("first", {"a": _stub("a", StageStatus.PASS, [[0, 10]])}),
        ("second", {"b": _stub("b", StageStatus.PASS, [[0, 10]])}),
    )
    if scope == "reader":
        monkeypatch.setattr(
            module,
            "read_file_episodes",
            lambda *args: {7: EpisodeReadError("bad parquet")},
        )
    else:
        monkeypatch.setattr(
            module,
            "read_file_episodes",
            lambda *args: {7: object()},
        )

        def fail_episode(*args):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(module, "evaluate_episode", fail_episode)

    outcome = module.process_work_item(
        item,
        None,
        None,
        {},
        {},
        groups,
        1,
    )[0]
    assert outcome.status == "failed"
    assert outcome.errors[0]["scope"] == scope
    assert set(outcome.errors[0]) == {"scope", "error"}
    assert type(outcome.errors[0]["error"]) is str
    assert outcome.stages == {
        "a": {"status": "skipped", "reason": "upstream_failed"},
        "b": {"status": "skipped", "reason": "upstream_failed"},
    }
    assert outcome.groups == [
        {
            "group": "first",
            "status": "skipped",
            "reason": "upstream_failed",
            "segments_after": None,
        },
        {
            "group": "second",
            "status": "skipped",
            "reason": "upstream_failed",
            "segments_after": None,
        },
    ]
