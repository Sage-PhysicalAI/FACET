#!/usr/bin/env python3
"""Create a derived Parquet with conservative episode-local track identities.

The source instance-segmentation dataset is read-only.  This postprocessor:

* suppresses overlapping duplicate tracks;
* creates hard cannot-link edges for co-visible non-duplicates;
* links only non-overlapping tracklets in the same episode and category;
* uses masked appearance, motion, scale and temporal-gap evidence;
* leaves low-confidence candidates unchanged and records them for review.

It never fills temporal mask gaps.  It changes identity IDs only and writes a
complete audit trail alongside a new dataset root.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Generator

import cv2
from dap.media.input import open_capture
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from scipy.optimize import linear_sum_assignment

from dap.annotations.instance_segmentation.coco_rle import decode_mask


@dataclass(frozen=True, order=True)
class TrackKey:
    episode_index: int
    category: str
    track_id: int


@dataclass
class Detection:
    row_index: int
    frame_index: int
    record: dict[str, Any]


@dataclass
class Track:
    key: TrackKey
    detections: dict[int, Detection] = field(default_factory=dict)

    @property
    def frames(self) -> list[int]:
        return sorted(self.detections)

    @property
    def start(self) -> int:
        return min(self.detections)

    @property
    def end(self) -> int:
        return max(self.detections)


@dataclass
class Node:
    node_id: int
    episode_index: int
    category: str
    sources: frozenset[TrackKey]
    detections: dict[int, Detection]
    head_feature: np.ndarray | None = None
    tail_feature: np.ndarray | None = None

    @property
    def frames(self) -> list[int]:
        return sorted(self.detections)

    @property
    def start(self) -> int:
        return min(self.detections)

    @property
    def end(self) -> int:
        return max(self.detections)


class UnionFind:
    def __init__(self, items: Iterable[Any]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: Any) -> Any:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: Any, b: Any) -> Any:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra
        return ra

    def groups(self) -> dict[Any, set[Any]]:
        result: dict[Any, set[Any]] = defaultdict(set)
        for item in self.parent:
            result[self.find(item)].add(item)
        return dict(result)


def bbox(record: dict[str, Any]) -> np.ndarray:
    return np.asarray(record["bbox_xyxy_norm"], dtype=np.float64)


def bbox_center(record: dict[str, Any]) -> np.ndarray:
    box = bbox(record)
    return np.asarray([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def bbox_area(record: dict[str, Any]) -> float:
    box = bbox(record)
    return max(1e-9, float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])))


def bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ba, bb = bbox(a), bbox(b)
    x1, y1 = np.maximum(ba[:2], bb[:2])
    x2, y2 = np.minimum(ba[2:], bb[2:])
    inter = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def mask(record: dict[str, Any]) -> np.ndarray:
    return decode_mask(
        bytes(record["mask_rle"]),
        int(record["mask_height"]),
        int(record["mask_width"]),
    ).astype(bool, copy=False)


def mask_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ma, mb = mask(a), mask(b)
    if ma.shape != mb.shape:
        mb = cv2.resize(
            mb.astype(np.uint8), (ma.shape[1], ma.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    union = int(np.logical_or(ma, mb).sum())
    return float(np.logical_and(ma, mb).sum()) / union if union else 0.0


def evenly_sample(values: list[int], limit: int) -> list[int]:
    if len(values) <= limit:
        return values
    indexes = np.linspace(0, len(values) - 1, limit).round().astype(int)
    return [values[int(i)] for i in sorted(set(indexes.tolist()))]


def record_quality(det: Detection) -> tuple[float, int]:
    score = float(det.record.get("score", float("-inf")))
    if not math.isfinite(score):
        score = float("-inf")
    return score, int(det.record.get("area", 0))


def overlap_metrics(a: Track, b: Track, sample_limit: int) -> dict[str, float | int]:
    shared = sorted(set(a.detections) & set(b.detections))
    sampled = evenly_sample(shared, sample_limit)
    mious: list[float] = []
    bious: list[float] = []
    distances: list[float] = []
    for frame_index in sampled:
        ra = a.detections[frame_index].record
        rb = b.detections[frame_index].record
        mious.append(mask_iou(ra, rb))
        bious.append(bbox_iou(ra, rb))
        distances.append(float(np.linalg.norm(bbox_center(ra) - bbox_center(rb))))
    return {
        "shared_frames": len(shared),
        "sampled_frames": len(sampled),
        "overlap_ratio": len(shared) / max(1, min(len(a.detections), len(b.detections))),
        "median_mask_iou": float(np.median(mious)) if mious else 0.0,
        "median_bbox_iou": float(np.median(bious)) if bious else 0.0,
        "median_center_distance": float(np.median(distances)) if distances else 1.0,
    }


def collect_tracks(
    episode_ids: list[int],
    frame_ids: list[int],
    annotations: list[list[dict[str, Any]] | None],
    selected: set[int] | None,
) -> dict[TrackKey, Track]:
    tracks: dict[TrackKey, Track] = {}
    for row_index, (episode, frame_index, records) in enumerate(
        zip(episode_ids, frame_ids, annotations)
    ):
        if selected is not None and episode not in selected:
            continue
        for record in records or []:
            key = TrackKey(episode, str(record["category"]), int(record["track_id"]))
            track = tracks.setdefault(key, Track(key))
            candidate = Detection(row_index, frame_index, record)
            current = track.detections.get(frame_index)
            if current is None or record_quality(candidate) > record_quality(current):
                track.detections[frame_index] = candidate
    return tracks


def classify_overlaps(
    tracks: dict[TrackKey, Track], args: argparse.Namespace
) -> tuple[UnionFind, set[frozenset[TrackKey]], list[dict[str, Any]]]:
    duplicate_candidates: list[tuple[float, TrackKey, TrackKey, dict[str, Any]]] = []
    cannot_link: set[frozenset[TrackKey]] = set()
    audit: list[dict[str, Any]] = []
    grouped: dict[tuple[int, str], list[Track]] = defaultdict(list)
    for track in tracks.values():
        grouped[(track.key.episode_index, track.key.category)].append(track)
    for group in grouped.values():
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                if a.end < b.start or b.end < a.start:
                    continue
                metrics = overlap_metrics(a, b, args.overlap_sample_frames)
                duplicate = (
                    metrics["shared_frames"] >= args.duplicate_min_shared_frames
                    and metrics["overlap_ratio"] >= args.duplicate_min_overlap_ratio
                    and metrics["median_mask_iou"] >= args.duplicate_min_mask_iou
                    and metrics["median_center_distance"] <= args.duplicate_max_center_distance
                )
                score = (
                    0.65 * float(metrics["median_mask_iou"])
                    + 0.20 * float(metrics["overlap_ratio"])
                    + 0.15 * max(0.0, 1.0 - float(metrics["median_center_distance"]) / 0.25)
                )
                pair = frozenset((a.key, b.key))
                decision = "duplicate_candidate" if duplicate else "cannot_link"
                if duplicate:
                    duplicate_candidates.append((score, a.key, b.key, metrics))
                else:
                    # Co-visible, non-duplicate instances can never be joined by
                    # a later transitive identity chain.
                    cannot_link.add(pair)
                audit.append(
                    {
                        "a": key_json(a.key),
                        "b": key_json(b.key),
                        **metrics,
                        "duplicate_score": score,
                        "decision": decision,
                    }
                )

    duplicate_uf = UnionFind(tracks)
    accepted: set[frozenset[TrackKey]] = set()
    for score, a, b, _ in sorted(duplicate_candidates, reverse=True, key=lambda x: x[0]):
        groups = duplicate_uf.groups()
        ga = groups[duplicate_uf.find(a)]
        gb = groups[duplicate_uf.find(b)]
        if any(frozenset((x, y)) in cannot_link for x in ga for y in gb):
            continue
        duplicate_uf.union(a, b)
        accepted.add(frozenset((a, b)))
    for row in audit:
        pair = frozenset((json_key(row["a"]), json_key(row["b"])))
        if row["decision"] == "duplicate_candidate":
            row["decision"] = "duplicate_accepted" if pair in accepted else "duplicate_rejected_constraint"
    return duplicate_uf, cannot_link, audit


def key_json(key: TrackKey) -> dict[str, Any]:
    return {
        "episode_index": key.episode_index,
        "category": key.category,
        "track_id": key.track_id,
    }


def json_key(value: dict[str, Any]) -> TrackKey:
    return TrackKey(int(value["episode_index"]), str(value["category"]), int(value["track_id"]))


def make_nodes(tracks: dict[TrackKey, Track], duplicate_uf: UnionFind) -> list[Node]:
    nodes: list[Node] = []
    groups = duplicate_uf.groups()
    for node_id, members in enumerate(
        sorted(groups.values(), key=lambda g: min((k.episode_index, k.category, tracks[k].start, k.track_id) for k in g))
    ):
        first = min(members)
        detections: dict[int, Detection] = {}
        for key in members:
            for frame_index, candidate in tracks[key].detections.items():
                current = detections.get(frame_index)
                if current is None or record_quality(candidate) > record_quality(current):
                    detections[frame_index] = candidate
        nodes.append(Node(node_id, first.episode_index, first.category, frozenset(members), detections))
    return nodes


def episode_video_offsets(task_json: Path, video: Path) -> dict[int, int]:
    payload = json.loads(task_json.read_text())
    episodes = payload.get("episodes", [])
    video_text = video.resolve().as_posix()

    def matches_video(item: dict[str, Any]) -> bool:
        recorded = Path(str(item.get("video", ""))).as_posix().lstrip("./")
        if not recorded:
            return False
        # task.json normally stores a dataset-relative path containing the
        # camera key. Match that full suffix so same-named shards from two
        # cameras cannot be mixed. Retain basename matching only for legacy
        # metadata which actually stored a bare filename.
        if "/" in recorded:
            return video_text == recorded or video_text.endswith(f"/{recorded}")
        return video.name == recorded

    matches = [item for item in episodes if matches_video(item)]
    if not matches:
        raise RuntimeError(f"task metadata contains no episodes for {video.name}: {task_json}")
    offset = 0
    result: dict[int, int] = {}
    for item in sorted(matches, key=lambda x: int(x["row_start"])):
        episode = int(item["episode_index"])
        if episode in result:
            raise RuntimeError(
                f"task metadata contains duplicate episode {episode} for {video}: {task_json}"
            )
        result[episode] = offset
        offset += int(item["frame_count"])
    return result


def appearance_feature(frame: np.ndarray, record: dict[str, Any], *,
                       colors: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray | None:
    """Extract the original masked descriptor, optionally reusing frame colors."""
    binary = mask(record)
    if binary.shape != frame.shape[:2]:
        binary = cv2.resize(
            binary.astype(np.uint8), (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    if int(binary.sum()) < 32:
        return None
    mask8 = (binary.astype(np.uint8) * 255)
    hsv, lab = colors if colors is not None else (
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    features: list[np.ndarray] = []
    for image, specs in (
        (hsv, ((0, 18, (0, 180)), (1, 8, (0, 256)), (2, 8, (0, 256)))),
        (lab, ((0, 12, (0, 256)), (1, 8, (0, 256)), (2, 8, (0, 256)))),
    ):
        for channel, bins, value_range in specs:
            hist = cv2.calcHist([image], [channel], mask8, [bins], list(value_range)).reshape(-1)
            total = float(hist.sum())
            features.append(hist / total if total else hist)
    pixels = lab[binary].astype(np.float32) / 255.0
    features.append(pixels.mean(axis=0))
    features.append(pixels.std(axis=0))
    vector = np.concatenate(features).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else None


def median_feature(features: list[np.ndarray]) -> np.ndarray | None:
    if not features:
        return None
    value = np.median(np.stack(features), axis=0)
    norm = float(np.linalg.norm(value))
    return (value / norm).astype(np.float32) if norm > 0 else None


def load_appearance(
    nodes: list[Node], video: Path, offsets: dict[int, int], samples: int,
    frame_spans: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requests: dict[int, list[tuple[int, str, Detection]]] = defaultdict(list)
    for node in nodes:
        frames = node.frames
        head = frames[:samples]
        tail = frames[-samples:]
        for side, selected in (("head", head), ("tail", tail)):
            for local_frame in selected:
                if node.episode_index not in offsets:
                    raise RuntimeError(f"missing video offset for episode {node.episode_index}")
                global_frame = offsets[node.episode_index] + local_frame
                requests[global_frame].append((node.node_id, side, node.detections[local_frame]))
    by_node: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    target_frames = sorted(requests)
    target_pos = 0
    decoded = 0
    if target_frames:
        with closing(_appearance_frames(video, frame_spans)) as images:
            for frame_index, frame in enumerate(images):
                target = target_frames[target_pos]
                if frame_index == target:
                    decoded += 1
                    colors = (cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                              cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
                    for node_id, side, detection in requests[target]:
                        feature = appearance_feature(frame, detection.record, colors=colors)
                        if feature is not None:
                            by_node[(node_id, side)].append(feature)
                    target_pos += 1
                    if target_pos == len(target_frames):
                        break
    if target_pos != len(target_frames):
        raise RuntimeError(
            f"video ended before requested frame {target_frames[target_pos]}: {video}"
        )
    for node in nodes:
        node.head_feature = median_feature(by_node[(node.node_id, "head")])
        node.tail_feature = median_feature(by_node[(node.node_id, "tail")])
    return {"requested_video_frames": len(target_frames), "decoded_targets": decoded}


def _appearance_frames(video: Path, frame_spans: dict[str, Any] | None) -> Generator[np.ndarray, None, None]:
    """Decode original RGB spans in episode order, preserving BGR appearance semantics."""
    if frame_spans is not None:
        from dap.media.video import frames

        for frame in frames(Path(frame_spans["root"]), frame_spans["spans"]):
            yield cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return
    capture = open_capture(str(video))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video: {video}")
        while True:
            success, frame = capture.read()
            if not success:
                return
            yield frame
    finally:
        capture.release()


def endpoint_center(node: Node, tail: bool) -> np.ndarray:
    frames = node.frames[-3:] if tail else node.frames[:3]
    return np.median(
        np.stack([bbox_center(node.detections[f].record) for f in frames]), axis=0
    )


def endpoint_area(node: Node, tail: bool) -> float:
    frames = node.frames[-3:] if tail else node.frames[:3]
    return float(np.median([bbox_area(node.detections[f].record) for f in frames]))


def predicted_center(node: Node, gap: int) -> np.ndarray:
    frames = node.frames[-5:]
    centers = np.stack([bbox_center(node.detections[f].record) for f in frames])
    if len(frames) < 2 or frames[-1] == frames[0]:
        return centers[-1]
    velocity = (centers[-1] - centers[0]) / float(frames[-1] - frames[0])
    velocity_norm = float(np.linalg.norm(velocity))
    if velocity_norm > 0.01:
        velocity *= 0.01 / velocity_norm
    return np.clip(centers[-1] + velocity * min(gap, 30), 0.0, 1.0)


def has_cannot_link(
    a_sources: Iterable[TrackKey],
    b_sources: Iterable[TrackKey],
    cannot_link: set[frozenset[TrackKey]],
) -> bool:
    return any(frozenset((a, b)) in cannot_link for a in a_sources for b in b_sources)


def link_metrics(a: Node, b: Node, max_gap: int) -> dict[str, float | int | None]:
    gap = b.start - a.end - 1
    appearance = None
    if a.tail_feature is not None and b.head_feature is not None:
        appearance = float(np.clip(np.dot(a.tail_feature, b.head_feature), 0.0, 1.0))
    center_distance = float(np.linalg.norm(predicted_center(a, gap) - endpoint_center(b, False)))
    motion_similarity = math.exp(-center_distance / 0.20)
    area_ratio = max(endpoint_area(a, True), endpoint_area(b, False)) / max(
        1e-9, min(endpoint_area(a, True), endpoint_area(b, False))
    )
    area_similarity = math.exp(-abs(math.log(area_ratio)))
    gap_similarity = math.exp(-gap / max(1.0, float(max_gap)))
    if appearance is None:
        score = None
    else:
        score = (
            0.55 * appearance
            + 0.20 * motion_similarity
            + 0.15 * area_similarity
            + 0.10 * gap_similarity
        )
    return {
        "gap_frames": gap,
        "appearance_similarity": appearance,
        "predicted_center_distance": center_distance,
        "motion_similarity": motion_similarity,
        "area_ratio": area_ratio,
        "area_similarity": area_similarity,
        "gap_similarity": gap_similarity,
        "score": score,
    }


def link_decision(metrics: dict[str, float | int | None], args: argparse.Namespace) -> str:
    """Classify one candidate link from its score and appearance evidence."""
    score = metrics["score"]
    if score is None:
        return "rejected_missing_appearance"
    if float(metrics["appearance_similarity"]) < args.min_appearance_similarity:
        return "rejected_appearance"
    if float(score) >= args.auto_link_threshold:
        return "auto_candidate"
    return "manual_review" if float(score) >= args.review_threshold else "rejected_low_score"


def select_links(
    nodes: list[Node], cannot_link: set[frozenset[TrackKey]], args: argparse.Namespace
) -> tuple[list[tuple[int, int, float]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    by_scope: dict[tuple[int, str], list[Node]] = defaultdict(list)
    for node in nodes:
        by_scope[(node.episode_index, node.category)].append(node)
    for group in by_scope.values():
        for a in group:
            for b in group:
                if a.node_id == b.node_id or a.end >= b.start:
                    continue
                gap = b.start - a.end - 1
                if gap > args.max_gap_frames:
                    continue
                if has_cannot_link(a.sources, b.sources, cannot_link):
                    continue
                metrics = link_metrics(a, b, args.max_gap_frames)
                candidates.append(
                    {
                        "from_node": a.node_id,
                        "to_node": b.node_id,
                        "episode_index": a.episode_index,
                        "category": a.category,
                        "from_source_track_ids": sorted(k.track_id for k in a.sources),
                        "to_source_track_ids": sorted(k.track_id for k in b.sources),
                        **metrics,
                        "decision": link_decision(metrics, args),
                    }
                )

    n = len(nodes)
    cost = np.full((n, 2 * n), 1e6, dtype=np.float64)
    for i in range(n):
        cost[i, n + i] = 1.0 - args.auto_link_threshold
    candidate_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    for candidate in candidates:
        if candidate["decision"] != "auto_candidate":
            continue
        i, j = int(candidate["from_node"]), int(candidate["to_node"])
        cost[i, j] = 1.0 - float(candidate["score"])
        candidate_by_pair[(i, j)] = candidate
    rows, cols = linear_sum_assignment(cost)
    proposed = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        candidate = candidate_by_pair.get((row, col))
        if candidate is not None:
            proposed.append((row, col, float(candidate["score"])))

    identity_uf = UnionFind([node.node_id for node in nodes])
    node_by_id = {node.node_id: node for node in nodes}
    accepted: list[tuple[int, int, float]] = []
    for source, target, score in sorted(proposed, key=lambda x: x[2], reverse=True):
        groups = identity_uf.groups()
        ga = groups[identity_uf.find(source)]
        gb = groups[identity_uf.find(target)]
        source_keys = set().union(*(node_by_id[i].sources for i in ga))
        target_keys = set().union(*(node_by_id[i].sources for i in gb))
        candidate = candidate_by_pair[(source, target)]
        if has_cannot_link(source_keys, target_keys, cannot_link):
            candidate["decision"] = "rejected_cluster_cannot_link"
            continue
        identity_uf.union(source, target)
        candidate["decision"] = "auto_accepted"
        accepted.append((source, target, score))
    for candidate in candidates:
        if candidate["decision"] == "auto_candidate":
            candidate["decision"] = "rejected_global_assignment"
    return accepted, candidates


def final_identity_mapping(
    nodes: list[Node], accepted: list[tuple[int, int, float]]
) -> tuple[dict[TrackKey, int], list[dict[str, Any]]]:
    uf = UnionFind([node.node_id for node in nodes])
    for a, b, _ in accepted:
        uf.union(a, b)
    node_by_id = {node.node_id: node for node in nodes}
    mapping: dict[TrackKey, int] = {}
    audit: list[dict[str, Any]] = []
    groups_by_episode: dict[int, list[set[int]]] = defaultdict(list)
    for group in uf.groups().values():
        episode = node_by_id[min(group)].episode_index
        groups_by_episode[episode].append(group)
    for episode, groups in groups_by_episode.items():
        original_id_owner: dict[int, str] = {}
        for group in groups:
            for node_id in group:
                for key in node_by_id[node_id].sources:
                    prior = original_id_owner.setdefault(key.track_id, key.category)
                    if prior != key.category:
                        raise RuntimeError(
                            f"source track_id {key.track_id} is not unique inside "
                            f"episode {episode}: categories {prior!r} and {key.category!r}"
                        )
        groups.sort(
            key=lambda group: (
                node_by_id[min(group)].category,
                min(node_by_id[i].start for i in group),
                min(k.track_id for i in group for k in node_by_id[i].sources),
            )
        )
        used_merged_ids: set[int] = set()
        for group in groups:
            sources = sorted(set().union(*(node_by_id[i].sources for i in group)))
            categories = {key.category for key in sources}
            if len(categories) != 1:
                raise AssertionError(f"cross-category identity cluster: {sources}")
            # Preserve a source ID exactly.  An untouched/low-confidence track
            # therefore keeps its original ID; an accepted chain uses its
            # smallest source ID as the canonical identity.
            merged_id = min(key.track_id for key in sources)
            if merged_id in used_merged_ids:
                raise RuntimeError(
                    f"canonical merged track ID collision in episode {episode}: {merged_id}"
                )
            used_merged_ids.add(merged_id)
            for key in sources:
                mapping[key] = merged_id
            audit.append(
                {
                    "episode_index": episode,
                    "merged_track_id": merged_id,
                    "category": next(iter(categories)),
                    "source_track_ids": [key.track_id for key in sources],
                    "start_frame": min(node_by_id[i].start for i in group),
                    "end_frame": max(node_by_id[i].end for i in group),
                    "source_node_ids": sorted(group),
                }
            )
    return mapping, audit


def rewrite_annotations(
    episode_ids: list[int],
    annotations: list[list[dict[str, Any]] | None],
    mapping: dict[TrackKey, int],
) -> tuple[list[list[dict[str, Any]] | None], int]:
    output: list[list[dict[str, Any]] | None] = []
    suppressed = 0
    for episode, records in zip(episode_ids, annotations):
        if records is None:
            output.append(None)
            continue
        by_identity: dict[tuple[str, int], dict[str, Any]] = {}
        for record in records:
            old_key = TrackKey(episode, str(record["category"]), int(record["track_id"]))
            if old_key not in mapping:
                new_record = dict(record)
                identity = (old_key.category, old_key.track_id)
            else:
                new_record = dict(record)
                new_record["track_id"] = mapping[old_key]
                identity = (old_key.category, mapping[old_key])
            current = by_identity.get(identity)
            candidate = Detection(-1, -1, new_record)
            if current is None:
                by_identity[identity] = new_record
            elif record_quality(candidate) > record_quality(Detection(-1, -1, current)):
                by_identity[identity] = new_record
                suppressed += 1
            else:
                suppressed += 1
        output.append([by_identity[key] for key in sorted(by_identity, key=lambda x: x[1])])
    return output, suppressed


def copy_metadata(
    input_parquet: Path,
    output_dataset: Path,
    audit: dict[str, Any],
    audit_path: Path,
) -> None:
    input_dataset = input_parquet.parents[2]
    source_meta = input_dataset / "meta"
    target_meta = output_dataset / "meta"
    if source_meta.is_dir():
        shutil.copytree(source_meta, target_meta, dirs_exist_ok=True)
    target_meta.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    partial_audit = audit_path.with_name(f".{audit_path.name}.partial-{os.getpid()}")
    partial_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    os.replace(partial_audit, audit_path)
    info_path = target_meta / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        try:
            audit_reference = str(audit_path.relative_to(output_dataset))
        except ValueError:
            audit_reference = str(audit_path)
        info.setdefault("annotation", {})["instance_reid"] = {
            "method": "episode_local_hard_constrained_reid",
            "identity_scope": "(episode_index, track_id)",
            "audit": audit_reference,
            "source_parquet": str(input_parquet),
        }
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frame-spans", type=Path, help="JSON containing source root and complete episode video spans")
    parser.add_argument("--task-json", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument(
        "--out-root",
        type=Path,
        help="legacy run root; writes the dataset below OUT_ROOT/instance_segmentation",
    )
    output.add_argument(
        "--output-dataset",
        type=Path,
        help="exact LeRobot v3 derived dataset root (production mode)",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="audit path; defaults to a shard/feature-specific file in production mode",
    )
    parser.add_argument("--episodes", default="", help="Optional comma-separated episode indexes")
    parser.add_argument("--appearance-samples", type=int, default=3)
    parser.add_argument("--max-gap-frames", type=int, default=1200)
    parser.add_argument("--overlap-sample-frames", type=int, default=12)
    parser.add_argument("--duplicate-min-shared-frames", type=int, default=3)
    parser.add_argument("--duplicate-min-overlap-ratio", type=float, default=0.50)
    parser.add_argument("--duplicate-min-mask-iou", type=float, default=0.65)
    parser.add_argument("--duplicate-max-center-distance", type=float, default=0.06)
    parser.add_argument("--min-appearance-similarity", type=float, default=0.82)
    parser.add_argument("--auto-link-threshold", type=float, default=0.84)
    parser.add_argument("--review-threshold", type=float, default=0.72)
    args = parser.parse_args(argv)
    if args.review_threshold > args.auto_link_threshold:
        parser.error("--review-threshold must not exceed --auto-link-threshold")
    if args.appearance_samples < 1 or args.max_gap_frames < 0:
        parser.error("appearance samples must be positive and max gap non-negative")
    output_dataset = (
        args.output_dataset.resolve()
        if args.output_dataset is not None
        else args.out_root.resolve() / "instance_segmentation"
    )
    if output_dataset == args.input_parquet.parents[2].resolve():
        parser.error("--out-root must differ from the source output root")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_parquet = args.input_parquet.resolve()
    field_name = args.column
    # Read one physical file without Hive partition inference. Dataset paths
    # contain ``schema=...`` and pq.read_table(path) otherwise injects a
    # synthetic dictionary<string> column into the derived Parquet.
    table = pq.ParquetFile(input_parquet).read().combine_chunks()
    if field_name not in table.column_names:
        raise RuntimeError(f"missing annotation column: {field_name}")
    episode_ids = [int(v) for v in table["episode_index"].to_pylist()]
    frame_ids = [int(v) for v in table["frame_index"].to_pylist()]
    annotations = table[field_name].to_pylist()
    selected = {int(v) for v in args.episodes.split(",") if v.strip()} or None
    tracks = collect_tracks(episode_ids, frame_ids, annotations, selected)
    if not tracks:
        raise RuntimeError("no tracks found in selected episodes")

    duplicate_uf, cannot_link, overlap_audit = classify_overlaps(tracks, args)
    nodes = make_nodes(tracks, duplicate_uf)
    offsets = episode_video_offsets(args.task_json.resolve(), args.video.resolve())
    appearance_audit = load_appearance(
        nodes, args.video.resolve(), offsets, args.appearance_samples,
        json.loads(args.frame_spans.read_text()) if args.frame_spans else None,
    )
    accepted_links, link_audit = select_links(nodes, cannot_link, args)
    mapping, identities = final_identity_mapping(nodes, accepted_links)
    rewritten, suppressed = rewrite_annotations(episode_ids, annotations, mapping)

    output_dataset = (
        args.output_dataset.resolve()
        if args.output_dataset is not None
        else args.out_root.resolve() / "instance_segmentation"
    )
    relative = Path("data") / input_parquet.parent.name / input_parquet.name
    output_parquet = output_dataset / relative
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    new_array = pa.array(rewritten, type=table.schema.field(field_name).type)
    lock_path = output_parquet.with_suffix(".parquet.reid.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output_table = (
            pq.ParquetFile(output_parquet).read().combine_chunks()
            if output_parquet.exists()
            else table
        )
        if output_table.num_rows != table.num_rows:
            raise RuntimeError(
                f"existing derived row count differs: {output_parquet}"
            )
        for index_name in ("episode_index", "frame_index", "timestamp"):
            if index_name in table.column_names and not output_table[index_name].equals(table[index_name]):
                raise RuntimeError(
                    f"existing derived index column differs ({index_name}): {output_parquet}"
                )
        # One parquet can carry several camera features, and one feature can
        # span several video shards. Update only this feature's selected
        # episodes while retaining all results already written by other jobs.
        if selected is not None and field_name in output_table.column_names:
            previous = output_table[field_name].to_pylist()
            merged_values = [
                value if episode in selected else previous[row]
                for row, (episode, value) in enumerate(zip(episode_ids, rewritten))
            ]
            new_array = pa.array(merged_values, type=table.schema.field(field_name).type)
        output_column_index = output_table.schema.get_field_index(field_name)
        if output_column_index >= 0:
            output_table = output_table.set_column(output_column_index, field_name, new_array)
        else:
            output_table = output_table.append_column(field_name, new_array)
        partial = output_parquet.with_name(f".{output_parquet.name}.partial-{os.getpid()}")
        pq.write_table(output_table, partial, compression="zstd")
        os.replace(partial, output_parquet)

    old_tracks = len(tracks)
    new_tracks = len(identities)
    audit = {
        "schema": "episode_local_hard_constrained_reid",
        "status": "passed",
        "source_parquet": str(input_parquet),
        "output_parquet": str(output_parquet),
        "source_video": str(args.video.resolve()),
        "source_parquet_size": input_parquet.stat().st_size,
        "source_parquet_mtime_ns": input_parquet.stat().st_mtime_ns,
        "column": field_name,
        "identity_scope": "(episode_index, track_id)",
        "hard_constraints": {
            "same_episode_only": True,
            "same_category_only": True,
            "overlapping_tracks_not_gap_linked": True,
            "co_visible_non_duplicates_create_cannot_link": True,
            "low_confidence_keeps_original_identity": True,
        },
        "config": {
            key.replace("_", "-"): value
            for key, value in vars(args).items()
            if isinstance(value, (str, int, float, bool))
        },
        "counts": {
            "source_tracks": old_tracks,
            "post_duplicate_nodes": len(nodes),
            "merged_tracks": new_tracks,
            "duplicate_edges_accepted": sum(
                row["decision"] == "duplicate_accepted" for row in overlap_audit
            ),
            "cannot_link_edges": len(cannot_link),
            "gap_links_accepted": len(accepted_links),
            "manual_review_candidates": sum(
                row["decision"] == "manual_review" for row in link_audit
            ),
            "same_frame_duplicate_records_suppressed": suppressed,
        },
        "appearance": appearance_audit,
        "overlap_pairs": overlap_audit,
        "gap_link_candidates": link_audit,
        "identities": identities,
    }
    if args.audit_json is not None:
        audit_path = args.audit_json.resolve()
    elif args.output_dataset is not None:
        safe_column = re.sub(r"[^A-Za-z0-9_.-]+", "_", field_name)
        audit_path = (
            output_dataset
            / "meta"
            / "reid"
            / safe_column
            / input_parquet.parent.name
            / f"{input_parquet.stem}.json"
        )
    else:
        audit_path = args.out_root.resolve() / "reid_audit.json"
    copy_metadata(input_parquet, output_dataset, audit, audit_path)
    logger.info("ReID merge counts={} output_parquet={} audit={}", audit["counts"], output_parquet, audit_path)


if __name__ == "__main__":
    main()
