"""Preserve failure ownership across shared model requests and Ray transport."""
from __future__ import annotations


class ModelRequestError(RuntimeError):
    """A failed model request with its original scheduler task identity."""

    def __init__(self, message: str, owner: str | None = None, detail: str | None = None) -> None:
        """Retain plain, pickle-compatible fields for controller recovery."""
        super().__init__(message)
        self.owner = owner
        self.detail = detail or message


class InterruptedModelRequest(ModelRequestError):
    """A peer invalidated the shared model; this task did not fail itself."""
