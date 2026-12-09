from types import SimpleNamespace
import numpy as np
from dfp.media.review import episode_video_segments
from dfp.io.results import episode_row
from dfp.runner.pipeline import EpisodeOutcome


def media(end=13):
    return SimpleNamespace(root_uri="mys3:s3://bucket/dataset", times=lambda ep,key:(SimpleNamespace(relpath="videos/shared.mp4",to_timestamp=end),np.array([10.,11.,12.])))


def test_full_bounds_do_not_depend_on_event_coverage():
    segments,error=episode_video_segments(SimpleNamespace(length=3),media(),"top")
    assert error is None
    assert segments==[{"uri":"mys3:s3://bucket/dataset/videos/shared.mp4","frame_range":[0,3],"time_range":[10.,13.]}]
    out=EpisodeOutcome(0,"kept",[[0,3]],{}, {},video_segments=segments)
    assert episode_row(out)["video_segments"]==segments


def test_missing_end_or_invalid_bounds_never_guesses_episode_extent():
    for end in (None,12,float("nan")):
        segments,error=episode_video_segments(SimpleNamespace(length=3),media(end),"top")
        assert not segments and error


def test_missing_context_stays_diagnostic_not_filter_failure():
    segments,error=episode_video_segments(SimpleNamespace(length=3),None,"top")
    assert segments==[] and error
    out=EpisodeOutcome(0,"kept",[[0,3]],{}, {},video_error=error)
    assert episode_row(out)["status"]=="kept"
    assert episode_row(out)["video_error"]==error
