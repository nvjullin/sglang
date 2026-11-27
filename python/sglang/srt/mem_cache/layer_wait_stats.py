"""Coverage of layered HiCache load-backs by the forward's per-layer waits.

A layered load-back copies host KV to device one layer at a time and records
a per-layer event; every pool accessor of the forward that reads a layer must
first wait on that layer's event of the batch's load slot
(``LayerDoneCounter.wait_until``). A read path that skips the wait reads a
layer whose copy may still be in flight.

With metrics enabled, the counter records every wait of a layered step: the
forward step (from one ``set_consumer`` to the next) that is the first to read
a load slot since ``update_producer`` filled it. At the end of that step it
reports the waits and the stage's layers that no wait covered. Later steps of
the same batch (its decodes) keep the slot index after the load was read, so
they are not layered steps. Python counters only: no host sync, no change to
what is waited on.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector


class LayerWaitKind(str, Enum):
    # A KV pool accessor, before it reads one layer.
    KV = "kv"
    # A DSA index-K accessor, before it reads one layer.
    INDEX_K = "index_k"
    # A captured graph's wait node, bound to the layer's load event before a
    # breakable replay (HiCacheGraphEvents.bind).
    GRAPH_EVENT = "graph_event"
    # A wait on layer L standing for layers 0..L (graph replays that skip the
    # accessors); load events of one slot complete in layer order.
    BARRIER = "barrier"


class LayerWaitStats:
    """Per-step wait coverage for a ``LayerDoneCounter`` of ``num_layers``."""

    def __init__(
        self, *, num_layers: int, metrics_collector: RadixCacheMetricsCollector
    ):
        self._num_layers = num_layers
        self._metrics_collector = metrics_collector
        # Load slots filled since a forward step last read them.
        self._unread_slots: set[int] = set()
        # Layers waited per kind in the open layered step; None outside one.
        self._step: Optional[dict[LayerWaitKind, set[int]]] = None

    def load_started(self, slot: int) -> None:
        self._unread_slots.add(slot)

    def begin_step(self, slot: int) -> None:
        self._end_step()
        if slot in self._unread_slots:
            self._unread_slots.remove(slot)
            self._step = {kind: set() for kind in LayerWaitKind}

    def record(self, kind: LayerWaitKind, layer: int) -> None:
        if self._step is not None:
            self._step[kind].add(layer)

    def _end_step(self) -> None:
        step = self._step
        if step is None:
            return
        self._step = None
        waited = set()
        for kind, kind_layers in step.items():
            if kind != LayerWaitKind.BARRIER:
                waited |= kind_layers
        barrier_through = max(step[LayerWaitKind.BARRIER], default=-1)
        covered = waited.union(range(barrier_through + 1)).intersection(
            range(self._num_layers)
        )
        self._metrics_collector.increment_layered_load_step(
            waits={kind.value: len(kind_layers) for kind, kind_layers in step.items()},
            unwaited_layers=self._num_layers - len(covered),
        )
