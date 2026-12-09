"""Exercise vendored SAM state transitions on CPU without importing model backends.

Extract the actual methods so these regressions run in the lightweight controller
environment. NumPy represents tensor slicing; no inference is substituted here.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pytest


@pytest.fixture
def tracker() -> Any:
    """Load actual SAM removal and propagation methods without GPU dependencies."""
    path = Path(__file__).resolve().parents[2] / "third_party/sam3/sam3/model/video_tracking_multiplex_demo.py"
    tree = ast.parse(path.read_text())
    source_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    names = {"remove_objects", "clear_all_points_in_frame", "_reset_tracking_results",
             "propagate_in_video", "_add_output_per_object"}
    methods = [node for node in source_class.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {method.name for method in methods} == names
    for method in methods:
        method.decorator_list = []
    wrapper = ast.ClassDef(name="Tracker", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    namespace: dict[str, Any] = {"Iterable": Iterable}
    exec(compile(module, str(path), "exec"), namespace)
    instance = namespace["Tracker"]()
    instance._obj_id_to_idx = lambda state, obj_id: state["obj_id_to_idx"][obj_id]
    instance._get_obj_num = lambda state: len(state["obj_ids"])
    instance._get_maskmem_pos_enc = lambda state, output: output["maskmem_pos_enc"]
    instance.use_memory_selection = False
    return instance


class Buckets:
    """Represent two independent buckets for deterministic memory slicing."""

    def remove_objects(self, indices: list[int], strict: bool) -> list[int]:
        """Keep buckets corresponding to surviving objects."""
        return [index for index in range(2) if index not in indices]


def frame_output() -> dict[str, Any]:
    """Build distinguishable per-object and per-bucket memory arrays."""
    return {"maskmem_features": np.array([[10], [20]]),
            "maskmem_pos_enc": [np.array([[100], [200]])],
            "obj_ptr": np.array([[1], [2]]),
            "pred_masks": np.array([[[10]], [[20]]]),
            "object_score_logits": np.array([[0.8], [0.9]]),
            "local_obj_id_to_idx": {10: 0, 20: 1}, "conditioning_objects": {1}}


def make_state(*, is_shared_seed: bool = False, has_second_condition: bool = False) -> dict[str, Any]:
    """Build an original seed object and a survivor introduced on a later frame."""
    cond = {0: frame_output()}
    non_cond = {1: frame_output()}
    if has_second_condition:
        cond[1] = non_cond.pop(1)
    return {
        "obj_ids": [10, 20], "obj_id_to_idx": {10: 0, 20: 1}, "obj_idx_to_id": {0: 10, 1: 20},
        "point_inputs_per_obj": {0: {}, 1: {}},
        "mask_inputs_per_obj": {0: {0: "mask-A"}, 1: {0 if is_shared_seed else 1: "mask-B"}},
        "output_dict": {"cond_frame_outputs": cond, "non_cond_frame_outputs": non_cond},
        "output_dict_per_obj": {i: {"cond_frame_outputs": dict(cond), "non_cond_frame_outputs": dict(non_cond)} for i in range(2)},
        "temp_output_dict_per_obj": {i: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}} for i in range(2)},
        "consolidated_frame_inds": {"cond_frame_outputs": set(cond), "non_cond_frame_outputs": set(non_cond)},
        "frames_already_tracked": {0: {"reverse": False}, 1: {"reverse": False}},
        "tracking_has_started": True, "first_ann_frame_idx": 0, "multiplex_state": Buckets(),
    }


def test_removal_preserves_later_survivor_condition(tracker: Any) -> None:
    """Removing the seed owner keeps the survivor's real memory and mask input."""
    state = make_state()
    remaining, _ = tracker.remove_objects(state, [10], need_output=False)
    assert remaining == [20]
    assert state["mask_inputs_per_obj"] == {0: {1: "mask-B"}}
    assert set(state["output_dict"]["cond_frame_outputs"]) == {1}
    assert state["first_ann_frame_idx"] == 1
    assert state["consolidated_frame_inds"] == {"cond_frame_outputs": {1}, "non_cond_frame_outputs": set()}
    output = state["output_dict"]["cond_frame_outputs"][1]
    np.testing.assert_array_equal(output["maskmem_features"], [[20]])
    np.testing.assert_array_equal(output["pred_masks"], [[[20]]])
    assert output["local_obj_id_to_idx"] == {20: 0}
    assert output["conditioning_objects"] == {0}
    assert 1 in state["output_dict_per_obj"][0]["cond_frame_outputs"]
    assert 1 not in state["output_dict_per_obj"][0]["non_cond_frame_outputs"]


@pytest.mark.parametrize("is_shared_seed,has_second_condition", [(True, False), (False, True)])
def test_removal_preserves_existing_conditions(tracker: Any, is_shared_seed: bool, has_second_condition: bool) -> None:
    """Shared seed and independently conditioned survivors retain their inputs."""
    state = make_state(is_shared_seed=is_shared_seed, has_second_condition=has_second_condition)
    tracker.remove_objects(state, [10], need_output=False)
    assert state["obj_ids"] == [20]
    assert state["output_dict"]["cond_frame_outputs"]
    assert state["mask_inputs_per_obj"][0]


def test_removal_of_all_objects_leaves_empty_state(tracker: Any) -> None:
    """Removing all objects does not retain a spurious conditioning reference."""
    state = make_state()
    remaining, _ = tracker.remove_objects(state, [10, 20], need_output=False)
    assert remaining == []
    assert state["output_dict"]["cond_frame_outputs"] == {}


def test_missing_object_removal_does_not_change_state(tracker: Any) -> None:
    """Non-strict removal of an unknown ID preserves existing state."""
    state = make_state()
    tracker.remove_objects(state, [30], need_output=False)
    assert state["obj_ids"] == [10, 20]
    assert set(state["output_dict"]["cond_frame_outputs"]) == {0}


def test_unrecoverable_condition_loss_still_fails(tracker: Any) -> None:
    """A survivor with no usable stored reference must not become successful output."""
    state = make_state()
    state["output_dict"]["non_cond_frame_outputs"].clear()
    tracker.remove_objects(state, [10], need_output=False)
    with pytest.raises(RuntimeError, match="No points are provided"):
        next(tracker.propagate_in_video(state, 2, 0, False))


def test_unencoded_reference_is_not_promoted(tracker: Any) -> None:
    """A mask without encoded memory cannot serve as a tracking condition."""
    state = make_state()
    state["output_dict"]["non_cond_frame_outputs"][1]["maskmem_features"] = None
    tracker.remove_objects(state, [10], need_output=False)
    assert state["output_dict"]["cond_frame_outputs"] == {}
    with pytest.raises(RuntimeError, match="No points are provided"):
        next(tracker.propagate_in_video(state, 2, 0, True))


def test_point_reference_and_temporary_outputs_are_promoted(tracker: Any) -> None:
    """Point-input survivors keep consistent packed, per-object and temp records."""
    state = make_state()
    state["mask_inputs_per_obj"][1].clear()
    state["point_inputs_per_obj"][1][1] = "point-B"
    state["temp_output_dict_per_obj"][1]["non_cond_frame_outputs"][1] = {"point": "B"}
    tracker.remove_objects(state, [10], need_output=False)
    assert state["point_inputs_per_obj"] == {0: {1: "point-B"}}
    assert state["temp_output_dict_per_obj"][0] == {
        "cond_frame_outputs": {1: {"point": "B"}}, "non_cond_frame_outputs": {}}


def test_later_survivor_can_be_removed_after_promotion(tracker: Any) -> None:
    """Promoted conditions still support full cleanup on subsequent deletion."""
    state = make_state()
    tracker.remove_objects(state, [10], need_output=False)
    tracker.remove_objects(state, [20], need_output=False)
    assert state["obj_ids"] == []
    assert state["output_dict"]["cond_frame_outputs"] == {}
    assert state["output_dict"]["non_cond_frame_outputs"] == {}
