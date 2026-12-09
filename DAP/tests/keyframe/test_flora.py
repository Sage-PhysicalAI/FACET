"""Verify native clock mapping and fixed-event captioning without model assets."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dap.annotations.keyframe.flora import segment_frame_range, select_contiguous_segments


@pytest.mark.parametrize('start,end,fps,length,expected', [
    (0, 1, 30., 100, (0, 29)), (.05, .10, 30., 100, (2, 2)),
    (1, 3.125, 30., 100, (30, 93)), (0, 1, 60., 100, (0, 59)),
    (0, 1, 29.97, 100, (0, 29)), (3, 4, 30., 100, (90, 99)),
])
def test_native_clock_maps_to_source_frames(start: float, end: float, fps: float, length: int,
                                           expected: tuple[int, int]) -> None:
    """Half-open real-time ticks retain exact source indexing and tail clips."""
    assert segment_frame_range(start, end, fps, length) == expected


@pytest.mark.parametrize('start,end', [(-1., 1.), (1., 1.), (float('nan'), 1.), (5., 6.)])
def test_invalid_native_intervals_fail(start: float, end: float) -> None:
    """Bad model ranges cannot become apparently valid annotations."""
    with pytest.raises(ValueError):
        segment_frame_range(start, end, 30., 100)


def test_adjacent_native_events_do_not_gain_artificial_overlap() -> None:
    """Ceiling start/end maps frame timestamps inside each half-open interval."""
    left = segment_frame_range(.05, .1, 30., 100)
    right = segment_frame_range(.1, .15, 30., 100)

    assert left[1] + 1 == right[0]














def test_flora_cannot_silently_use_different_asset_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pinned revision mismatches fail before loading model libraries or weights."""
    import sys
    from dap.annotations.keyframe.flora import FloraSegmenter

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setenv('FLORA_RUNTIME_ROOT', str(tmp_path / 'runtime'))
    monkeypatch.setenv('FLORA_MODEL_CACHE', str(tmp_path / 'models'))
    with pytest.raises(ValueError, match='revision'):
        FloraSegmenter({'flora_revision': 'expected-adapter', 'flora_base_revision': 'expected-base'})


def test_native_loading_diagnostic_sets_are_json_serializable() -> None:
    """Transformers 5.8 returns empty key sets that native audits must retain."""
    import json
    from dap.annotations.keyframe.flora import FloraSegmenter

    segmenter = object.__new__(FloraSegmenter)
    segmenter.records = {}
    record = {'base_loading_info': {'missing_keys': set(), 'unexpected_keys': set(),
                                   'mismatched_keys': [], 'error_msgs': []}, 'gdn_values_exact': True}

    segmenter._record_model_load('MODEL_LOADED.json', record)

    saved = json.loads(json.dumps(segmenter.records))['MODEL_LOADED.json']
    assert saved['base_loading_info']['missing_keys'] == []
    assert saved['base_loading_info']['unexpected_keys'] == []
    assert saved['gdn_values_exact'] is True
    assert record['base_loading_info']['missing_keys'] == set()


@pytest.mark.parametrize('extra', [[(264, 407)], [(264, 407), (180, 327), (0, 407)]])
def test_longest_chain_wins_over_multiple_spanning_events(extra: list[tuple[int, int]]) -> None:
    """Episode 3000 keeps its five-event full chain, including duration ties."""
    bounds = [(0, 175), (176, 215), (216, 271), (272, 327), (328, 407)]
    events = [{'start_frame': start, 'end_frame': end} for start, end in bounds + extra]
    original = [dict(event) for event in events]
    retained, audit = select_contiguous_segments(list(reversed(events)), 408)
    assert [(event['start_frame'], event['end_frame']) for event in retained] == bounds
    assert len(audit[0]['raw_segment_indices']) == 5
    assert events == original


@pytest.mark.parametrize('bounds,length,expected', [
    ([(0, 15), (8, 23)], 24, [(0, 15), (16, 23)]),
    ([(0, 15), (0, 15)], 16, [(0, 15)]),
    ([(0, 31), (0, 7), (16, 31)], 32, [(0, 31)]),
    ([(4, 7), (16, 23)], 30, [(0, 15), (16, 29)]),
    ([(8, 15)], 24, [(0, 23)]),
    ([(0, 7), (8, 15), (24, 27), (28, 31)], 36, [(0, 7), (8, 23), (24, 27), (28, 35)]),
    ([(8, 23), (0, 11), (20, 31)], 32, [(0, 7), (8, 23), (24, 31)]),
])
def test_chains_fill_gaps_tails_duplicates_and_partial_overlaps(
    bounds: list[tuple[int, int]], length: int, expected: list[tuple[int, int]],
) -> None:
    """Earlier chains own conflicts; later chains supply only uncovered frames."""
    events = [{'start_frame': start, 'end_frame': end} for start, end in bounds]
    retained, audit = select_contiguous_segments(events, length)
    assert [(event['start_frame'], event['end_frame']) for event in retained] == expected
    assert [frame for event in retained for frame in range(event['start_frame'], event['end_frame'] + 1)] == list(range(length))
    assert all('coverage_source' in event for event in retained)
    assert audit


def test_one_source_event_can_supply_two_uncovered_pieces() -> None:
    """A later broad event may fill both sides of a longer continuous chain."""
    events = [{'start_frame': start, 'end_frame': end} for start, end in
              [(4, 11), (12, 23), (0, 15)]]
    retained, _ = select_contiguous_segments(events, 24)
    assert [(event['start_frame'], event['end_frame']) for event in retained] == [(0, 3), (4, 11), (12, 23)]


@pytest.mark.parametrize('events,length', [([], 20), ([{'start_frame': 0, 'end_frame': 2}], 0),
    ([{'start_frame': 0, 'end_frame': 20}], 20)])
def test_invalid_external_intervals_still_fail(events: list[dict[str, int]], length: int) -> None:
    """Do not mistake missing or invalid model outputs for repairable topology."""
    with pytest.raises(ValueError):
        select_contiguous_segments(events, length)


def test_global_chains_preserve_middle_singleton() -> None:
    """A short standalone event between two disjoint chains stays a separate segment."""
    bounds = [(0, 19), (20, 39), (45, 46), (50, 69), (70, 99)]
    events = [{'start_frame': start, 'end_frame': end} for start, end in bounds]

    retained, audit = select_contiguous_segments(events, 100)

    assert audit[0]['candidate_maximal_chains'] == [[3, 4], [0, 1], [2]]
    assert [item['phase'] for item in audit[:3]] == ['continuous_chain', 'continuous_chain', 'continuous_chain']
    assert [(s['start_frame'], s['end_frame']) for s in retained
            if s['coverage_source']['raw_segment_index'] == 2] == [(45, 49)]
    assert [frame for s in retained for frame in range(s['start_frame'], s['end_frame'] + 1)] == list(range(100))


def test_longer_isolated_interval_precedes_shorter_multi_event_chain() -> None:
    """A single interval competes by duration and can outrank a shorter chain."""
    events = [{'start_frame': start, 'end_frame': end} for start, end in [(0, 99), (20, 29), (30, 39)]]
    retained, _ = select_contiguous_segments(events, 100)
    assert [(s['start_frame'], s['end_frame']) for s in retained] == [(0, 99)]


def test_all_branching_maximal_chains_are_found_before_selection() -> None:
    """Discover both alternatives at a fork before deciding which chain owns it."""
    events = [{'start_frame': start, 'end_frame': end} for start, end in
              [(0, 9), (10, 19), (10, 29), (20, 39), (30, 39)]]
    _, audit = select_contiguous_segments(events, 40)
    assert audit[0]['candidate_maximal_chains'] == [[0, 1, 3], [0, 2, 4]]


@pytest.mark.parametrize('start_us,expected', [(0, [0, 16, 32]), (100000, [6, 22, 38]),
    (31380000, [2008, 2024, 2040])])
def test_adaptive_windows_select_actual_source_frames(start_us: int, expected: list[int]) -> None:
    """Off-grid repair windows retain native tolerance without dropping slots."""
    from fractions import Fraction

    from dap.annotations.keyframe.flora import _source_frame_plan

    def temporal_frame_plan(window: object, points: list[Fraction]) -> dict[str, Any]:
        """Enforce the native nearest-frame tolerance on three requested slots."""
        requested = [start_us + index * 250000 for index in range(3)]
        indices = [min(range(len(points)), key=lambda index: (abs(points[index] - time), index))
                   for time in requested]
        assert all(abs(points[index] - time) <= 125000
                   for index, time in zip(indices, requested))
        assert len(set(indices)) == len(indices)
        return {'source_frame_indices': indices, 'actual_pts_us': [points[index] for index in indices]}

    plan = _source_frame_plan(SimpleNamespace(temporal_frame_plan=temporal_frame_plan), object(), 2042, 64.)

    assert plan['source_frame_indices'] == expected
    assert plan['actual_pts_us'] == [Fraction(index * 250000, 16) for index in expected]
