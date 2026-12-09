"""Model substitutes for the migrated process-boundary regression contracts."""

import os
import time
from typing import Any

from dap.contracts import ArtifactWriter


class EchoAnnotator:
    """Echo structured inputs from a real persistent model interpreter."""

    def setup(self, params: dict[str, Any]) -> None:
        """Retain caller values without invoking a shell."""
        self.params = params

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Return inputs and device identity or inject an explicit process failure."""
        if self.params.get("mode") == "failure":
            raise ValueError("injected model failure")
        if self.params.get("mode") == "timeout":
            time.sleep(30)
        return [{"params": self.params, "work": work, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")}]

    def close(self) -> None:
        """The fixture owns no model handles."""
