"""Explicit cross-file video spans retain episode offsets after compaction."""

import pyarrow as pa

from dap.outputs.video_metadata import selected_video_columns


def test_custom_spans_keep_episode_offsets_and_clear_unselected_pointers() -> None:
    """Compact each output file separately without losing episode-frame provenance."""
    spans = [{"path": "videos/camera/file1.mp4", "start": 12, "stop": 14, "episode_start": 0},
             {"path": "videos/camera/file2.mp4", "start": 0, "stop": 3, "episode_start": 2}]
    table = pa.Table.from_pylist([{"episode_index": 1, "videos/camera/spans": spans},
                                 {"episode_index": 2, "videos/camera/spans": spans}])
    artifacts = {
        "file1": {"metadata": {"kind": "video", "camera": "camera", "source_video": spans[0]["path"],
                 "frame_mapping": [{"episode_index": 1, "episode_start": 0, "output_start": 0, "output_stop": 2}]}},
        "file2": {"metadata": {"kind": "video", "camera": "camera", "source_video": spans[1]["path"],
                 "frame_mapping": [{"episode_index": 1, "episode_start": 2, "output_start": 0, "output_stop": 3}]}},
    }
    result = selected_video_columns(table, "camera", "edge_camera", {1}, artifacts, 30.)
    assert result["videos/edge_camera/spans"].to_pylist() == [[
        {"path": "videos/edge_camera/file1.mp4", "start": 0, "stop": 2, "episode_start": 0},
        {"path": "videos/edge_camera/file2.mp4", "start": 0, "stop": 3, "episode_start": 2},
    ], None]
