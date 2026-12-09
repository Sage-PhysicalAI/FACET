#!/usr/bin/env python3
"""Validate an episode-scoped instance column in a derived LeRobot shard."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from loguru import logger

from dap.lerobot.reader import INDEX_COLUMNS
from dap.annotations.instance_segmentation.schema import feature_arrow_type
from dap.annotations.instance_segmentation.coco_rle import decode_mask


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--episodes", required=True, help="comma-separated episode IDs")
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    selected = {int(value) for value in args.episodes.split(",") if value.strip()}
    source = pq.ParquetFile(args.source_parquet).read(columns=list(INDEX_COLUMNS)).combine_chunks()
    output = pq.ParquetFile(args.output_parquet).read(columns=[*INDEX_COLUMNS, args.column]).combine_chunks()
    errors: list[str] = []
    if source.num_rows != output.num_rows:
        errors.append(f"row count differs: source={source.num_rows} output={output.num_rows}")
    for name in INDEX_COLUMNS:
        if not source[name].equals(output[name]):
            errors.append(f"index column differs: {name}")
    if not output.schema.field(args.column).type.equals(feature_arrow_type()):
        errors.append(f"unexpected Arrow type for {args.column}")

    episode_ids = [int(value) for value in output["episode_index"].to_pylist()]
    frame_ids = [int(value) for value in output["frame_index"].to_pylist()]
    annotations = output[args.column].to_pylist()
    episode_rows: dict[int, list[int]] = defaultdict(list)
    for row_index, episode in enumerate(episode_ids):
        if episode in selected:
            episode_rows[episode].append(row_index)

    selected_row_count = sum(len(rows) for rows in episode_rows.values())
    if selected_row_count != args.expected_frames:
        errors.append(
            f"selected frame count differs: {selected_row_count} != {args.expected_frames}"
        )

    episode_summary: dict[str, Any] = {}
    sampled_rles = 0
    unreadable_rles: list[dict[str, Any]] = []
    for episode in sorted(selected):
        rows = episode_rows.get(episode, [])
        null_rows = [row for row in rows if annotations[row] is None]
        local_ids = [frame_ids[row] for row in rows]
        if local_ids != list(range(len(rows))):
            errors.append(f"episode {episode} frame_index is not contiguous from zero")
        tracks: dict[tuple[str, int], int] = defaultdict(int)
        frames_with_detection = 0
        detections = 0
        first_record_by_track: dict[tuple[str, int], dict[str, Any]] = {}
        for row in rows:
            records = annotations[row] or []
            if records:
                frames_with_detection += 1
            detections += len(records)
            for record in records:
                key = (str(record["category"]), int(record["track_id"]))
                tracks[key] += 1
                first_record_by_track.setdefault(key, record)
        for (category, track_id), record in first_record_by_track.items():
            try:
                decode_mask(
                    record["mask_rle"],
                    int(record["mask_height"]),
                    int(record["mask_width"]),
                )
                sampled_rles += 1
            except Exception as exc:  # pragma: no cover - only corrupt output
                unreadable_rles.append(
                    {
                        "episode": episode,
                        "category": category,
                        "track_id": track_id,
                        "error": str(exc),
                    }
                )
        episode_summary[str(episode)] = {
            "rows": len(rows),
            "frame_range": [local_ids[0], local_ids[-1]] if local_ids else None,
            "null_rows": len(null_rows),
            "frames_with_detection": frames_with_detection,
            "detections": detections,
            "tracks": len(tracks),
            "tracks_by_category": {
                category: len({track for cat, track in tracks if cat == category})
                for category in sorted({cat for cat, _ in tracks})
            },
        }
        if null_rows:
            errors.append(f"episode {episode} contains {len(null_rows)} null annotation rows")

    if unreadable_rles:
        errors.append(f"{len(unreadable_rles)} sampled Parquet RLE masks are unreadable")
    unselected_non_null = sum(
        1
        for episode, records in zip(episode_ids, annotations)
        if episode not in selected and records is not None
    )
    summary = {
        "status": "passed" if not errors else "failed",
        "source_parquet": str(args.source_parquet),
        "output_parquet": str(args.output_parquet),
        "column": args.column,
        "track_identity_scope": "(episode_index, track_id)",
        "source_rows": source.num_rows,
        "selected_episodes": sorted(selected),
        "selected_frames": selected_row_count,
        "unselected_non_null_rows": unselected_non_null,
        "episodes": episode_summary,
        "sampled_parquet_rles": sampled_rles,
        "unreadable_parquet_rles": unreadable_rles,
        "errors": errors,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    logger.info("ReID validation column={} episodes={} frames={} detections checked status={}",
                args.column, sorted(selected), selected_row_count, "passed" if not errors else "failed")
    if errors:
        raise ValueError(f"ReID validation failed with {len(errors)} error(s); report: {args.out_json}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
