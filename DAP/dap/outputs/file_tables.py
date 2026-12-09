"""Bounded worker-local alignment for exclusively owned output Parquet files."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3


def assemble_file(source_path: Path, output_path: Path, part_paths: list[Path], *, dense: bool,
                  max_cached_parts: int, batch_size: int = 512,
                  schema_metadata: dict[bytes, bytes] | None = None,
                  preserve_columns: tuple[str, ...] = ()) -> int:
    """Align camera parts on disk without loading a complete output file.

    The disk index records row locations, never feature values. Input parts must
    be bounded by their pipeline writer. Sparse outputs use empty lists for
    absent cameras; dense outputs preserve null versus valid empty detections.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dap.lerobot.reader import INDEX_COLUMNS
    from dap.outputs.metadata import table_metadata
    from dap.outputs.parquet import merge_parts, missing_value

    if not part_paths or batch_size < 1 or max_cached_parts < 1:
        raise ValueError("File assembly needs parts and positive batch/cache limits")
    fields: dict[str, pa.Field] = {}
    template = pq.ParquetFile(part_paths[0]).schema_arrow
    database = output_path.with_suffix(".sqlite")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def decorate(schema: pa.Schema) -> pa.Schema:
        """Attach the feature-metadata convention of the node that owns the columns."""
        return table_metadata(pa.Table.from_batches([], schema=schema), fields).schema

    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE rows (idx INTEGER, camera TEXT, part INTEGER, position INTEGER, PRIMARY KEY(idx, camera))")
        for number, path in enumerate(part_paths):
            parquet = pq.ParquetFile(path)
            names = [name for name in parquet.schema_arrow.names if name not in INDEX_COLUMNS]
            if len(names) != 1:
                raise ValueError("A camera part must contain exactly one feature column")
            camera = names[0]
            field = parquet.schema_arrow.field(camera)
            if camera in fields and fields[camera] != field:
                raise ValueError("Camera schema changed within an output file")
            fields[camera] = field
            position = 0
            for batch in parquet.iter_batches(batch_size=batch_size, columns=["index"]):
                try:
                    connection.executemany("INSERT INTO rows VALUES (?, ?, ?, ?)",
                                           ((index, camera, number, position + offset)
                                            for offset, index in enumerate(batch.column(0).to_pylist())))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate camera/source index") from exc
                position += batch.num_rows
        connection.commit()
        features = [fields[name] for name in sorted(fields)]
        schema = pa.schema([template.field(name) for name in INDEX_COLUMNS] + features, metadata=template.metadata)
        if dense:
            schema = decorate(schema)
        if schema_metadata:
            schema = schema.with_metadata({**(schema.metadata or {}), **schema_metadata})
        original = pq.ParquetFile(source_path)
        preserved = [name for name in preserve_columns if name in original.schema_arrow.names]
        if preserved:
            # Preserved source columns keep their own types; source file metadata travels with them.
            schema = pa.schema([schema.field(name) for name in INDEX_COLUMNS]
                               + [original.schema_arrow.field(name) for name in preserved] + features,
                               metadata={**(schema.metadata or {}), **(original.schema_arrow.metadata or {}),
                                         **(schema_metadata or {})})
            schema = decorate(schema)
        previous_index = -1
        matched = count = 0

        @lru_cache(maxsize=max_cached_parts)
        def read_part(number: int) -> pa.Table:
            """Reuse a bounded camera part across adjacent source batches."""
            return pq.ParquetFile(part_paths[number]).read()

        with pq.ParquetWriter(output_path, schema, compression="zstd", use_dictionary=False,
                              write_page_checksum=True) as writer:
            for batch in original.iter_batches(batch_size=batch_size, columns=[*INDEX_COLUMNS, *preserved]):
                source = pa.Table.from_batches([batch])
                indices = source["index"].to_pylist()
                if indices[0] <= previous_index or any(left >= right for left, right in zip(indices, indices[1:])):
                    raise ValueError("Source indices must be strictly increasing")
                previous_index = indices[-1]
                locations: dict[int, list[int]] = defaultdict(list)
                query = "SELECT part, position FROM rows WHERE idx IN (" + ",".join("?" for _ in indices) + ")"
                for number, position in connection.execute(query, indices):
                    locations[number].append(position)
                    matched += 1
                if not locations and not dense:
                    continue
                tables = [read_part(number).take(positions) for number, positions in locations.items()]
                merged = merge_parts(source.select(list(INDEX_COLUMNS)), None, tables, dense=dense) if tables else source.select(list(INDEX_COLUMNS))
                for name in preserved:
                    merged = merged.append_column(name, source[name] if dense else source[name].take(
                        [indices.index(index) for index in merged["index"].to_pylist()]))
                for name in fields:
                    if name not in merged.column_names:
                        dtype = fields[name].type
                        merged = merged.append_column(name, pa.array([missing_value(dtype, dense)] * merged.num_rows, type=dtype))
                merged = pa.Table.from_arrays([merged[name] for name in schema.names], schema=schema)
                writer.write_table(merged)
                count += merged.num_rows
            if matched != connection.execute("SELECT COUNT(*) FROM rows").fetchone()[0]:
                raise ValueError("Parts contain indices absent from their source file")
        read_part.cache_clear()
    database.unlink()
    if not count:
        raise ValueError("Output file must not be empty")
    return count


def split_sparse_file(path: Path, directory: Path, *, batch_size: int = 512) -> list[Path]:
    """Split a previously published sparse feature file into bounded camera parts.

    Empty-list cells denote absent samples and are omitted, allowing a later
    camera or episode to fill those cells without duplicating indexed entries.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from dap.lerobot.reader import INDEX_COLUMNS

    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for position, batch in enumerate(pq.ParquetFile(path).iter_batches(batch_size=batch_size)):
        table = pa.Table.from_batches([batch])
        for index, feature in enumerate(table.column_names[len(INDEX_COLUMNS):]):
            selected = table.select([*INDEX_COLUMNS, feature]).filter(pc.greater(pc.list_value_length(table[feature]), 0))
            if not len(selected):
                continue
            part = directory / f'{position:08d}-{index:04d}.parquet'
            pq.write_table(selected, part, compression='zstd')
            parts.append(part)
    return parts
