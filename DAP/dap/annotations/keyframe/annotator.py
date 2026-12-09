"""Native Flora episode annotation with immutable subtask publication."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dap.contracts import ArtifactWriter

if TYPE_CHECKING:
    from dap.annotations.keyframe.flora_pipeline import FloraPipeline


class KeyframeAnnotator:
    """Reuse the existing two-model Flora pipeline across episode requests."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Retain one pipeline; model stages own their existing serialized entries."""
        self.native_pipeline: FloraPipeline | None = None
        self.params: dict[str, Any] = {}

    def setup(self, params: dict[str, Any]) -> None:
        """Load the native Flora model pair."""
        from dap.annotations.keyframe.flora_pipeline import FloraPipeline

        self.params = params
        self.native_pipeline = FloraPipeline(params)

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Write the unchanged native subtask schema and per-episode audit evidence."""
        from dap.annotations.keyframe.subtasks import write_subtasks

        if self.native_pipeline is None:
            raise RuntimeError('Keyframe setup must complete before annotation')
        episode = work['episodes'][0]
        result = self.native_pipeline.annotate(work, output.root)
        result['source_video'] = f"{work['dataset_uri']}/{episode['videos'][work['camera']][0]['path']}"
        artifacts = write_subtasks(work, output, result)
        for path in sorted((output.root / 'flora').glob('*.json')):
            relative = path.relative_to(output.root).as_posix()
            logical = (f"keyframe/{work['dataset_key']}/review/{work['camera']}/"
                       f"episode_{episode['episode_index']:06d}/{relative}")
            artifacts.append({'path': relative, 'logical_path': logical,
                              'quality_status': 'passed', 'metadata': {'kind': 'review'}})
        return artifacts

    def close(self) -> None:
        """Release both native model stages."""
        if self.native_pipeline is not None:
            self.native_pipeline.close()
            self.native_pipeline = None
