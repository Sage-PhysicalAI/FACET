"""Prepare exact episode tables and bounded video access without full staging."""
from __future__ import annotations

from contextlib import contextmanager
import base64
import json
from pathlib import Path
from typing import Any, Iterator


from dap.contracts import ObjectRef, relative_key
from dap.storage.objects import ObjectStore


def episode_table(store: ObjectStore, reference: ObjectRef, episodes: set[int]) -> Any:
    """Read all columns of selected episode rows, pruning unrelated row groups.

    Missing statistics trigger an episode-column read, never an unconditional
    download of the object. Original schema metadata and row order are retained.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    with store.open_reader(reference) as reader:
        parquet = pq.ParquetFile(reader)
        if "episode_index" not in parquet.schema_arrow.names:
            raise ValueError(f"Episode Parquet lacks episode_index: {reference.key}")
        column = next(i for i in range(parquet.metadata.num_columns)
                      if parquet.metadata.schema.column(i).path == "episode_index")
        groups = []
        values = pa.array(sorted(episodes), type=parquet.schema_arrow.field("episode_index").type)
        for number in range(parquet.num_row_groups):
            stats = parquet.metadata.row_group(number).column(column).statistics
            if stats is not None and stats.has_min_max:
                if not any(stats.min <= episode <= stats.max for episode in episodes):
                    continue
            else:
                index = parquet.read_row_group(number, columns=["episode_index"])
                if not pc.any(pc.is_in(index["episode_index"], value_set=values)).as_py():
                    continue
            groups.append(number)
        table = parquet.read_row_groups(groups)
        return table.filter(pc.is_in(table["episode_index"], value_set=values))


def _write_episode_metadata(work: dict[str, Any], key: str, reference: dict[str, Any], path: Path) -> None:
    """Reconstruct a typed task-local episode table from the frozen plan snapshot."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    snapshot = work.get('episode_metadata', {}).get(key)
    if snapshot is None:
        raise ValueError(f'Regenerate the plan to capture episode metadata: {key}')
    if snapshot['source'] != reference:
        raise ValueError(f'Planned episode metadata source version differs: {key}')
    schema = pa.ipc.read_schema(pa.BufferReader(base64.b64decode(snapshot['arrow_schema'], validate=True)))
    rows = [episode['metadata_row'] for episode in work['episodes'] if episode['metadata_file'] == key]
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression='zstd')


@contextmanager
def prepare_episode_inputs(
    store: ObjectStore, work: dict[str, Any], root: Path, *, max_bytes: int = 100 * 1024**3,
) -> Iterator[None]:
    """Materialize selected rows and expose only planned physical video spans.

    Source metadata/identities are unchanged. Video descriptors point at original
    local files or a task-local pinned range proxy; no source MP4 is copied.
    Episode metadata is reconstructed from typed plan snapshots. Numeric Parquet
    rows use pinned random reads without shared file caching. All source access
    ends before the task's temporary directory is removed.
    """
    import pyarrow.parquet as pq

    from dap.media.input import descriptor_path
    from dap.storage._video_proxy import VideoProxy

    episodes = {episode["episode_index"] for episode in work["episodes"]}
    references = work.get("files", work.get("source_versions", {}))
    spans: dict[str, list[tuple[int, int]]] = {}
    for episode in work["episodes"]:
        for camera_spans in episode["videos"].values():
            for span in camera_spans:
                if span["path"] in references:
                    spans.setdefault(span["path"], []).append((span["start"], span["stop"]))
    data_paths = {span["path"] for episode in work["episodes"] for span in episode["data_spans"]}
    proxy = VideoProxy() if store.root is None and spans else None
    written = 0
    try:
        for key, value in references.items():
            path = root / relative_key(key)
            if key.endswith(".mp4"):
                if key not in spans:
                    continue
                reference = ObjectRef(**value)
                if proxy is not None:
                    uri, _ = proxy.add(store, reference)
                else:
                    if store.stat(key) != reference:
                        raise ValueError(f"Pinned source video changed: {key}")
                    uri = str(store._path(key))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                descriptor_path(path).write_text(json.dumps({"version": 1, "uri": uri,
                    "source": value, "spans": sorted(set(spans[key]))}))
                continue
            if key.startswith("videos/") and key.endswith(".parquet") and key.removesuffix(".parquet") + ".mp4" not in spans:
                continue
            reference = ObjectRef(**value)
            if key.startswith('meta/episodes/') and key.endswith('.parquet'):
                _write_episode_metadata(work, key, value, path)
            elif key.endswith(".parquet") and (key in data_paths or key.startswith("videos/")):
                table = episode_table(store, reference, episodes)
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, path, compression="zstd")
            else:
                store.download(reference, path)
            written += path.stat().st_size
            if written > max_bytes:
                raise ValueError("Prepared episode tables/assets exceed scratch capacity")
        yield
        if proxy is not None:
            proxy.check()
        else:
            for key in spans:
                if store.stat(key) != ObjectRef(**references[key]):
                    raise ValueError(f"Pinned source video changed while processing episode: {key}")
    except BaseException:
        if proxy is not None:
            proxy.check()
        raise
    finally:
        if proxy is not None:
            proxy.close()
