from __future__ import annotations

from dataclasses import dataclass, field

import pyarrow as pa

from dap.annotations.visual_features.storage.batches import FeatureBatches


@dataclass(slots=True)
class FeatureShardAccumulator:
    """Collect DINOv2 batches until a target row count is reached."""

    target_rows: int
    _chunks: list[FeatureBatches] = field(default_factory=list, init=False)
    _row_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Require a positive integer target row count."""

        if (
            isinstance(self.target_rows, bool)
            or not isinstance(self.target_rows, int)
            or self.target_rows < 1
        ):
            raise ValueError("target_rows must be a positive integer")

    @property
    def is_empty(self) -> bool:
        """Return whether the accumulator contains no batches."""

        return not self._chunks

    @property
    def ready(self) -> bool:
        """Return whether buffered rows have reached the target size."""

        return self._row_count >= self.target_rows

    def add(self, batches: FeatureBatches) -> None:
        """Validate and append a batch while updating the buffered row count."""

        if not isinstance(batches, FeatureBatches):
            raise TypeError("batches must be FeatureBatches")
        self._chunks.append(batches)
        self._row_count += batches.frames.num_rows

    def pop_shard(self) -> FeatureBatches:
        """Combine buffered batches into one aligned shard and empty the accumulator."""

        if self.is_empty:
            raise RuntimeError("cannot pop an empty shard")
        result = FeatureBatches(
            *(
                _combine([getattr(item, name) for item in self._chunks])
                for name in ("frames", "features")
            )
        )
        self._chunks.clear()
        self._row_count = 0
        return result


def _combine(batches: list[pa.RecordBatch]) -> pa.RecordBatch:
    """Combine batches with matching schemas into one contiguous Arrow batch."""

    schema = batches[0].schema
    if any(
        not batch.schema.equals(schema, check_metadata=True) for batch in batches[1:]
    ):
        raise ValueError("batch schemas differ within a shard")
    table = pa.Table.from_batches(batches, schema=schema).combine_chunks()
    return table.to_batches(max_chunksize=table.num_rows)[0]
