from __future__ import annotations

from _thread import LockType
from contextlib import nullcontext

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar, cast

import pyarrow as pa
from loguru import logger

from dap.annotations.visual_features.records import DecodedFrame, MediaSamplePlan
if TYPE_CHECKING:
    from dap.annotations.visual_features.model_utils import RgbImage
from dap.annotations.visual_features.storage.batches import FeatureBatches
from dap.annotations.visual_features.storage.sharding import FeatureShardAccumulator
from dap.annotations.visual_features.storage.writer import WrittenPart

_END = object()
_PROGRESS_INTERVAL_FRAMES = 1024

PreparedBatch = TypeVar("PreparedBatch")
FrameFeatures = TypeVar("FrameFeatures")


class PreparedFeatureExtractor(Protocol[PreparedBatch, FrameFeatures]):
    """Feature extractor split into CPU preparation and device inference."""

    def prepare(self, rgb_images: Sequence[RgbImage]) -> PreparedBatch:
        """Prepare one decoded RGB batch on CPU."""

        ...

    def extract_prepared(
        self,
        prepared: PreparedBatch,
    ) -> Sequence[FrameFeatures]:
        """Run device inference for one prepared batch."""

        ...


class FeatureWriter(Protocol):
    """Writer operations required by the parallel runtime."""

    def write_part(self, batches: FeatureBatches) -> None:
        """Stage one aligned feature batch."""

        ...

    def finalize(self) -> tuple[WrittenPart, ...]:
        """Return validated task-local output parts."""

        ...

    def abort(self) -> None:
        """Discard staged output after a failure."""

        ...


@dataclass(frozen=True, slots=True)
class ParallelStageSeconds:
    """Active wall time spent inside each overlapped pipeline stage."""

    decode: float
    preprocess: float
    gpu: float
    write_and_qc: float


@dataclass(frozen=True, slots=True)
class ParallelRunResult:
    """Pipeline-neutral result returned by the shared parallel stages."""

    media_count: int
    frame_count: int
    files: tuple[WrittenPart, ...]
    elapsed_seconds: float
    stage_seconds: ParallelStageSeconds


@dataclass(frozen=True, slots=True)
class _PreparedFrames(Generic[PreparedBatch]):
    """Aligned frame metadata and model inputs passed from CPU to GPU stages."""

    frames: pa.RecordBatch
    inputs: PreparedBatch


@dataclass(frozen=True, slots=True)
class _StageFailure:
    """A worker exception paired with its originating pipeline stage."""

    stage: str
    error: BaseException


@dataclass(slots=True)
class _MutableStats:
    """Stage timings and media counts accumulated during one parallel run."""

    media_count: int = 0
    decode_seconds: float = 0.0
    preprocess_seconds: float = 0.0
    gpu_seconds: float = 0.0
    write_seconds: float = 0.0


def run_parallel_stages(
    plans: tuple[MediaSamplePlan, ...],
    *,
    batch_size: int,
    rows_per_part: int,
    prefetch_batches: int,
    pipeline_label: str,
    decode_media: Callable[[MediaSamplePlan], Iterator[DecodedFrame]],
    extractor: PreparedFeatureExtractor[PreparedBatch, FrameFeatures],
    writer: FeatureWriter,
    build_frames: Callable[[Sequence[DecodedFrame]], pa.RecordBatch],
    build_features: Callable[
        [pa.RecordBatch, Sequence[FrameFeatures]],
        FeatureBatches,
    ],
    inference_lock: LockType | None = None,
) -> ParallelRunResult:
    """Overlap stages using queue limits validated by the pipeline entry point."""

    _positive_int("batch_size", batch_size)

    raw_queue: Queue[object] = Queue(maxsize=prefetch_batches)
    prepared_queue: Queue[object] = Queue(maxsize=prefetch_batches)
    result_queue: Queue[object] = Queue(maxsize=prefetch_batches)
    failures: Queue[_StageFailure] = Queue()
    stop = Event()
    stats = _MutableStats()
    written_files: list[WrittenPart] = []

    threads = (
        Thread(
            target=_decode_worker,
            name=f"{pipeline_label.lower()}-decode",
            args=(iter(plans), batch_size, decode_media, raw_queue, failures, stop, stats),
        ),
        Thread(
            target=_preprocess_worker,
            name=f"{pipeline_label.lower()}-preprocess",
            args=(extractor, build_frames, raw_queue, prepared_queue, failures, stop, stats),
        ),
        Thread(
            target=_writer_worker,
            name=f"{pipeline_label.lower()}-writer",
            args=(writer, rows_per_part, result_queue, failures, stop, stats, written_files),
        ),
    )

    started = perf_counter()
    for thread in threads:
        thread.start()

    processed_frames = 0
    next_progress = _PROGRESS_INTERVAL_FRAMES
    try:
        while True:
            item = _receive(prepared_queue, failures=failures, stop=stop)
            if item is _END:
                break
            if not isinstance(item, _PreparedFrames):
                raise TypeError("preprocess stage returned an invalid value")
            with inference_lock if inference_lock is not None else nullcontext():
                stage_started = perf_counter()
                features = extractor.extract_prepared(item.inputs)
            batches = build_features(item.frames, features)
            stats.gpu_seconds += perf_counter() - stage_started
            _send_or_raise(result_queue, batches, failures=failures, stop=stop)
            processed_frames += batches.frames.num_rows
            if processed_frames >= next_progress:
                logger.info("Extracted {} {} frames", processed_frames, pipeline_label)
                next_progress += _PROGRESS_INTERVAL_FRAMES

        _send_or_raise(result_queue, _END, failures=failures, stop=stop)
        for thread in threads:
            thread.join()
        if not failures.empty():
            _raise_worker_failure(failures, pipeline_label=pipeline_label)
    except BaseException:
        stop.set()
        for thread in threads:
            thread.join()
        writer.abort()
        raise

    elapsed = perf_counter() - started
    logger.info(
        "Completed {} media, {} frames, {} data files in {:.2f}s ({:.2f} fps); "
        "pipeline={} decode={:.3f}s preprocess={:.3f}s "
        "inference_and_batch={:.3f}s write_and_qc={:.3f}s (stages overlap)",
        stats.media_count,
        processed_frames,
        len(written_files),
        elapsed,
        processed_frames / elapsed,
        pipeline_label,
        stats.decode_seconds,
        stats.preprocess_seconds,
        stats.gpu_seconds,
        stats.write_seconds,
    )
    return ParallelRunResult(
        media_count=stats.media_count,
        frame_count=processed_frames,
        files=tuple(written_files),
        elapsed_seconds=elapsed,
        stage_seconds=ParallelStageSeconds(
            decode=stats.decode_seconds,
            preprocess=stats.preprocess_seconds,
            gpu=stats.gpu_seconds,
            write_and_qc=stats.write_seconds,
        ),
    )


def _decode_worker(
    plans: Iterator[MediaSamplePlan],
    batch_size: int,
    decode_media: Callable[[MediaSamplePlan], Iterator[DecodedFrame]],
    output: Queue[object],
    failures: Queue[_StageFailure],
    stop: Event,
    stats: _MutableStats,
) -> None:
    """Decode plans into bounded frame batches and forward worker failures."""

    pending: list[DecodedFrame] = []
    try:
        for plan in plans:
            stats.media_count += 1
            logger.info(
                "Decoding media {}: {} ({} requests)",
                stats.media_count,
                plan.media.source_relpath,
                len(plan.requests),
            )
            decoded = decode_media(plan)
            while True:
                stage_started = perf_counter()
                try:
                    frame = next(decoded)
                except StopIteration:
                    stats.decode_seconds += perf_counter() - stage_started
                    break
                stats.decode_seconds += perf_counter() - stage_started
                pending.append(frame)
                if len(pending) == batch_size:
                    if not _send(output, tuple(pending), stop=stop):
                        return
                    pending.clear()
        if pending and not _send(output, tuple(pending), stop=stop):
            return
        _send(output, _END, stop=stop)
    except BaseException as error:
        _fail("decode", error, failures=failures, stop=stop)


def _preprocess_worker(
    extractor: PreparedFeatureExtractor[PreparedBatch, FrameFeatures],
    build_frames: Callable[[Sequence[DecodedFrame]], pa.RecordBatch],
    source: Queue[object],
    output: Queue[object],
    failures: Queue[_StageFailure],
    stop: Event,
    stats: _MutableStats,
) -> None:
    """Prepare CPU inputs and aligned metadata for each decoded batch."""

    try:
        while (item := _receive_worker(source, stop=stop)) is not None:
            if item is _END:
                _send(output, _END, stop=stop)
                return
            if not isinstance(item, tuple) or not item:
                raise TypeError("decode stage returned an invalid value")
            stage_started = perf_counter()
            frames = build_frames(item)
            inputs = extractor.prepare([frame.rgb for frame in item])
            stats.preprocess_seconds += perf_counter() - stage_started
            if not _send(output, _PreparedFrames(frames, inputs), stop=stop):
                return
    except BaseException as error:
        _fail("preprocess", error, failures=failures, stop=stop)


def _writer_worker(
    writer: FeatureWriter,
    rows_per_part: int,
    source: Queue[object],
    failures: Queue[_StageFailure],
    stop: Event,
    stats: _MutableStats,
    results: list[WrittenPart],
) -> None:
    """Accumulate feature batches, write parts, and clean up write failures."""

    accumulator = FeatureShardAccumulator(rows_per_part)
    try:
        while (item := _receive_worker(source, stop=stop)) is not None:
            if item is _END:
                stage_started = perf_counter()
                if not accumulator.is_empty:
                    writer.write_part(accumulator.pop_shard())
                results.extend(writer.finalize())
                stats.write_seconds += perf_counter() - stage_started
                return
            stage_started = perf_counter()
            accumulator.add(cast(FeatureBatches, item))
            if accumulator.ready:
                writer.write_part(accumulator.pop_shard())
            stats.write_seconds += perf_counter() - stage_started
    except BaseException as error:
        writer.abort()
        _fail("write", error, failures=failures, stop=stop)


def _send(output: Queue[object], value: object, *, stop: Event) -> bool:
    """Enqueue a value while running, returning false if cancellation is requested."""

    while not stop.is_set():
        try:
            output.put(value, timeout=0.1)
            return True
        except Full:
            continue
    return False


def _send_or_raise(
    output: Queue[object],
    value: object,
    *,
    failures: Queue[_StageFailure],
    stop: Event,
) -> None:
    """Enqueue a value or propagate the worker failure that stopped the pipeline."""

    if not _send(output, value, stop=stop):
        _raise_worker_failure(failures, pipeline_label="feature")


def _receive(
    source: Queue[object],
    *,
    failures: Queue[_StageFailure],
    stop: Event,
) -> object:
    """Wait for a stage result or propagate the worker failure that cancelled it."""

    while not stop.is_set():
        try:
            return source.get(timeout=0.1)
        except Empty:
            continue
    _raise_worker_failure(failures, pipeline_label="feature")


def _receive_worker(source: Queue[object], *, stop: Event) -> object | None:
    """Wait for a worker input, returning None when cancellation is requested."""

    while not stop.is_set():
        try:
            return source.get(timeout=0.1)
        except Empty:
            continue
    return None


def _fail(
    stage: str,
    error: BaseException,
    *,
    failures: Queue[_StageFailure],
    stop: Event,
) -> None:
    """Record the originating worker failure and request cancellation of all stages."""

    failures.put(_StageFailure(stage, error))
    stop.set()


def _raise_worker_failure(
    failures: Queue[_StageFailure],
    *,
    pipeline_label: str,
) -> None:
    """Raise a stage-specific runtime error chained from the original exception."""

    try:
        failure = failures.get_nowait()
    except Empty as error:
        raise RuntimeError(f"parallel {pipeline_label} pipeline stopped") from error
    raise RuntimeError(f"{failure.stage} stage failed") from failure.error


def _positive_int(name: str, value: object) -> None:
    """Require a positive integer, excluding boolean values."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
