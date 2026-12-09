from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")

from dfp.diagnostics.video import FrameWriter, decode_frames  # noqa: E402


def synth_video(path, frames, fps=30):
    """Write a video whose every frame encodes its own index in pixel 0,0."""
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0"}
        for index in range(frames):
            array = np.zeros((64, 64, 3), dtype=np.uint8)
            array[:, :] = (index * 4, index * 4, index * 4)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def decoded_index(array):
    return int(round(float(array[32, 32, 0]) / 4.0))


def synth_vfr_video(path, pts_ms):
    """Write a video whose frame timing is assigned explicitly, not derived
    from a nominal encoder rate.

    Every synth_video fixture above is constant-frame-rate: pts == index / fps
    exactly, so PTS-proximity matching and a forbidden round(pts * fps) frame
    number derivation always agree on it. This fixture assigns each frame's
    pts directly at irregular spacing (in milliseconds) so the two schemes can
    genuinely disagree, the way they would on real variable-frame-rate data.
    """
    import av
    from fractions import Fraction

    with av.open(str(path), mode="w") as container:
        # No `rate=` kwarg: passing one makes libx264 snap frames back onto a
        # constant-rate grid, which is exactly the irregularity we need to
        # preserve here.
        stream = container.add_stream("libx264")
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0", "bf": "0"}
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, pts in enumerate(pts_ms):
            array = np.zeros((64, 64, 3), dtype=np.uint8)
            array[:, :] = (index * 4, index * 4, index * 4)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_decode_uses_a_non_zero_from_timestamp(tmp_path):
    # 40 frames, not more: synth_video stores the index as index*4 in a uint8
    # channel, so 64 frames is the ceiling before the value overflows -- and the
    # *4 spacing is load-bearing, because an rgb24 -> yuv420p -> rgb24 round trip
    # is off by about one grey level even at crf 0.
    path = synth_video(tmp_path / "v.mp4", 40)
    # Episode starts 1.0 s into the shared file and samples three rows.
    query = [1.0 + offset for offset in (0.0, 1 / 30, 2 / 30)]

    got = list(decode_frames(path, query, tolerance=0.5 / 30))

    assert [item[0] for item in got] == [0, 1, 2]
    assert [decoded_index(item[1]) for item in got] == [30, 31, 32]


def test_row_clock_differs_from_stream_rate(tmp_path):
    """meta.fps drives the query, never the stream's own rate.

    With data at 30 Hz and video at 15 Hz, row 30 must resolve to 1.0 s. Using
    video_fps would look up 2.0 s and silently return the wrong frame.
    """
    path = synth_video(tmp_path / "v.mp4", 60, fps=15)
    query = [30 / 30.0]

    got = list(decode_frames(path, query, tolerance=0.5 / 15))

    assert decoded_index(got[0][1]) == 15


def test_query_beyond_the_stream_reports_unmatched(tmp_path):
    path = synth_video(tmp_path / "v.mp4", 30)

    got = list(decode_frames(path, [0.0, 99.0], tolerance=0.5 / 30))

    assert got[0][1] is not None
    assert got[1] == (1, None)


def test_decode_frames_rejects_a_non_finite_query_time(tmp_path):
    """Reproduces the reviewer's [0.0, 1/30, nan, 3/30, 4/30] case.

    Before this fix, the cursor stalled on the NaN target forever (the
    advance condition `frame_time - targets[cursor] > tolerance` is False for
    NaN), silently reporting the two perfectly good later frames as
    unmatched: [(0,'FRAME'), (1,'FRAME'), (2,None), (3,None), (4,None)]. It
    must now raise instead of ever reaching that silent, wrong output.
    """
    path = synth_video(tmp_path / "v.mp4", 20)

    with pytest.raises(ValueError, match=r"query_times\[2\].*nan"):
        list(
            decode_frames(
                path,
                [0.0, 1 / 30, float("nan"), 3 / 30, 4 / 30],
                tolerance=0.5 / 30,
            )
        )


def test_decode_frames_rejects_an_out_of_order_query_time(tmp_path):
    path = synth_video(tmp_path / "v.mp4", 20)

    with pytest.raises(ValueError, match="non-decreasing"):
        list(decode_frames(path, [3 / 30, 2 / 30, 1 / 30], tolerance=0.5 / 30))


class _FakeStream:
    def __init__(self, time_base):
        self.time_base = time_base


class _FakeStreams:
    def __init__(self, stream):
        self.video = [stream]


class _FakeContainer:
    """Enough of an av.container to drive decode_frames' error paths."""

    def __init__(self, stream, frames):
        self.streams = _FakeStreams(stream)
        self._frames = frames

    def seek(self, *args, **kwargs):
        pass

    def decode(self, stream):
        return iter(self._frames)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _FakeFrame:
    pts = None


def test_decode_frames_rejects_a_stream_without_time_base(monkeypatch):
    from dfp.diagnostics import video as video_module

    class _FakeAv:
        def open(self, path):
            return _FakeContainer(_FakeStream(None), [])

    monkeypatch.setattr(video_module, "require_av", lambda: _FakeAv())

    with pytest.raises(ValueError, match="time_base"):
        list(decode_frames("fake.mp4", [0.0], tolerance=0.01))


def test_decode_frames_rejects_a_frame_without_pts(monkeypatch):
    from dfp.diagnostics import video as video_module

    class _FakeAv:
        def open(self, path):
            return _FakeContainer(_FakeStream(1 / 30), [_FakeFrame()])

    monkeypatch.setattr(video_module, "require_av", lambda: _FakeAv())

    with pytest.raises(ValueError, match="pts"):
        list(decode_frames("fake.mp4", [0.0], tolerance=0.5 / 30))


def test_pts_matching_rejects_the_nominal_rate_derivation(tmp_path):
    """PTS-proximity matching must disagree with round(pts * nominal_fps).

    Frame 1 is deliberately timed at 48 ms, not the nominal-30fps slot of
    33.3 ms. A query at 30 ms is 18 ms away from frame 1 -- outside the
    16.667 ms tolerance -- so real PTS-proximity matching correctly reports
    no match at all. But round(0.030 * 30) == round(0.048 * 30) == 1: both
    the query and frame 1 land in nominal slot 1, so an implementation that
    derives an integer frame number from a nominal rate instead of comparing
    decoded PTS directly would wrongly return frame 1 here.
    """
    path = synth_vfr_video(tmp_path / "vfr.mp4", pts_ms=[0, 48, 200])

    got = list(decode_frames(path, [0.030], tolerance=0.5 / 30))

    assert len(got) == 1
    index, frame = got[0]
    assert index == 0
    assert frame is None


def test_writer_round_trips_frame_count(tmp_path):
    import av

    out = tmp_path / "out.mp4"
    with FrameWriter(out, width=64, height=64, fps=30.0, crf=20) as writer:
        for _ in range(10):
            writer.write(np.full((64, 64, 3), 128, dtype=np.uint8))

    with av.open(str(out)) as container:
        assert sum(1 for _ in container.decode(container.streams.video[0])) == 10


def test_writer_pads_odd_dimensions(tmp_path):
    import av

    out = tmp_path / "odd.mp4"
    with FrameWriter(out, width=65, height=63, fps=30.0, crf=20) as writer:
        writer.write(np.full((63, 65, 3), 200, dtype=np.uint8))

    with av.open(str(out)) as container:
        stream = container.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (66, 64)
