"""Shared visual feature encoding and sampling constants."""

OUTPUT_SCHEMA_VERSION = "1.0"
SAMPLE_ID_VERSION = "1.0"

RESIZE_POLICY = "openpi_resize_with_pad_bilinear_zero"

LEROBOT_V3_INDEX_COLUMNS = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)

MIN_SAMPLE_FPS = 2.0
MAX_SAMPLE_FPS = 30.0
MICROSECONDS_PER_SECOND = 1_000_000
