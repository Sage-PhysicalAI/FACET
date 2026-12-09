"""Episode-level application of pinned global similarity decisions."""

from dataclasses import dataclass
import re

from ..storage import canonicalize_root_uri
from ..storage.artifacts import read_artifact, digest
from ..statistics.episode_similarity import FEATURE_VERSION
from .base import BaseFilter, FilterDefinition, StageResult, StageStatus
from .events import review_event, number


@dataclass
class EpisodeSimilaritySchema:
    type: str = "EpisodeSimilarityFilter"
    statistics_uri: str = ""
    statistics_sha256: str = ""


def _resolve(cfg, source_path):
    from ..storage import is_s3_uri

    if not cfg["statistics_uri"] or not re.fullmatch(
        "[0-9a-f]{64}", cfg["statistics_sha256"]
    ):
        raise ValueError("statistics_uri and pinned statistics_sha256 are required")
    if not is_s3_uri(cfg["statistics_uri"]):
        cfg["statistics_uri"] = str(
            (source_path.parent / cfg["statistics_uri"]).resolve()
        )
    artifact = read_artifact(cfg["statistics_uri"], cfg["statistics_sha256"])
    if artifact.get("format_version") != 1 or artifact.get("method") != FEATURE_VERSION:
        raise ValueError("unsupported similarity artifact")
    cfg["artifact"] = artifact
    return cfg


def _bind(cfg, dataset):
    from dataclasses import asdict
    from ..lerobot.meta import load_meta
    from ..storage import open_storage

    root = canonicalize_root_uri(dataset["root_uri"])
    artifact = cfg.pop("artifact")
    matches = [s for s in artifact["sources"] if s["root_uri"] == root]
    if len(matches) != 1:
        raise ValueError("dataset root missing or duplicated in similarity statistics")
    source = matches[0]
    meta = load_meta(open_storage(root), dataset["duplicate_episode_policy"])
    if (
        digest({k: asdict(v) for k, v in sorted(meta.snapshot.items())})
        != source["snapshot_sha256"]
    ):
        raise ValueError("dataset changed since similarity statistics")
    decisions = read_artifact(source["decisions_uri"], source["decisions_sha256"])[
        "decisions"
    ]
    rows = {str(r.episode_index): r.length for r in meta.episodes}
    if set(rows) != set(decisions):
        raise ValueError("similarity decisions do not cover dataset episodes")
    for eid, decision in decisions.items():
        if (
            type(decision.get("keep")) is not bool
            or decision.get("length") != rows[eid]
        ):
            raise ValueError("invalid similarity decision")
    cfg["decisions"] = decisions
    cfg["analysis"] = artifact["analysis"]
    return cfg


class EpisodeSimilarityFilter(BaseFilter):
    unit = "episode"

    def evaluate(self, episode):
        decision = self.config["decisions"].get(str(episode.index))
        if (
            decision is None
            or episode.frame_offset != 0
            or episode.length != decision["length"]
        ):
            raise ValueError(
                "similarity filter requires a complete, covered episode; place it before trimming"
            )
        metrics = dict(decision, statistics_sha256=self.config["statistics_sha256"])
        events = []
        if not decision["keep"]:
            threshold = self.config["analysis"]["distance_threshold"]
            reason = (
                f"整条 episode 因 state 轨迹相似而剔除；"
                f"保留代表={decision['representative_root']}，"
                f"episode={decision['representative_episode_index']}；"
                f"归一化特征距离={number(decision['distance'])}，"
                f"阈值={number(threshold)}。"
                "事件覆盖整条 episode，不表示每一帧均存在质量异常。"
            )
            event = review_event(
                episode, self.stage_name, "episode_similarity_duplicate", reason
            )
            event.update(
                representative_root=decision["representative_root"],
                representative_episode_index=decision["representative_episode_index"],
                distance=decision["distance"],
                distance_threshold=threshold,
                statistics_sha256=self.config["statistics_sha256"],
            )
            events.append(event)
        return StageResult(
            StageStatus.PASS if decision["keep"] else StageStatus.FILTER,
            None,
            metrics,
            events=events,
        )


FILTER_DEFINITION = FilterDefinition(
    EpisodeSimilarityFilter,
    EpisodeSimilaritySchema,
    resolve_config=_resolve,
    bind_dataset=_bind,
)
