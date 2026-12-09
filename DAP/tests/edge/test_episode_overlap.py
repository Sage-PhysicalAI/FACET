"""Shared edge rings stay protected until results belong to each CPU caller."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dap.annotations.edge.streaming import overlapped_predictions


@pytest.mark.parametrize('fail', [False, True])
def test_cpu_preparation_overlaps_but_device_completion_is_exclusive(fail: bool) -> None:
    """Peer preparation and prior output can run around a serialized GPU stage."""
    gate = Lock()
    first_inference = Event()
    peer_prepared = Event()
    output_processed = Event()
    entered: list[int] = []
    drained: list[bool] = []

    def prepare(images: list[np.ndarray]) -> tuple[int, None]:
        """Prepare peer input while the first result is still on device."""
        identity = int(images[0][0])
        if identity == 2:
            assert first_inference.wait(5)
            peer_prepared.set()
        return identity, None

    def transfer(identity: int, size: None) -> int:
        """Assert shared ring access belongs to the protected interval."""
        assert gate.locked()
        entered.append(identity)
        return identity

    def enqueue(identity: int) -> Any:
        """Keep a fake asynchronous device result alive until materialized."""
        assert gate.locked()

        def result() -> np.ndarray:
            """A peer cannot enter the model until CPU ownership is established."""
            assert gate.locked()
            if identity == 1:
                first_inference.set()
                assert peer_prepared.wait(5)
                assert entered == [1]
                if fail:
                    raise RuntimeError('injected asynchronous GPU failure')
            else:
                assert output_processed.wait(5)
            return np.array([identity])

        return SimpleNamespace(result=result, prediction_seconds=0.)

    backend = SimpleNamespace(prepare_cpu_batch=prepare, transfer_batch=transfer,
                              enqueue_prepared=enqueue, synchronize=lambda: drained.append(gate.locked()))

    def consume(identity: int) -> list[int]:
        """Process completed output while the next episode owns the GPU."""
        iterator = overlapped_predictions(iter([[(0, 0, np.array([identity]))]]),
                                          backend, inference_lock=gate)
        try:
            values = [int(batch.edges[0]) for batch in iterator]
            return values
        finally:
            if identity == 1:
                output_processed.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(consume, 1)
        assert first_inference.wait(5)
        second = pool.submit(consume, 2)
        if fail:
            with pytest.raises(RuntimeError, match='asynchronous GPU failure'):
                first.result(timeout=10)
            assert drained == [True]
        else:
            assert first.result(timeout=10) == [1]
        assert second.result(timeout=10) == [2]
    assert not gate.locked()
