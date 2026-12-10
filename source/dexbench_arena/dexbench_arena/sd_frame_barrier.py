# SPDX-License-Identifier: Apache-2.0
"""Hold SyntheticData's post-process tick until every render product it reads has delivered its frame."""

from __future__ import annotations

import logging
import threading
import time

import carb.eventdispatcher
import omni.kit.app
import omni.usd
from pxr import PhysicsSchemaTools, Sdf

logger = logging.getLogger(__name__)

NEW_FRAME_SUBSCRIPTION_ORDER = 1_000_000
"""After SyntheticData's own ``new_frame`` subscriber (default order 0) on the same dispatch."""


class SdFrameBarrier:
    """Wait in the post-process tick for this update's ``new_frame`` of every live render product."""

    def __init__(self, timeout_s: float = 5.0):
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        self.timeout_s = timeout_s
        self._cond = threading.Condition()
        self._delivered: dict[int, int] = {}
        """Product path handle -> new_frame events since the last tick."""
        self._expected: set[int] = set()
        """Products that delivered in the previous tick window: the ones this tick waits for."""
        self._silent_reported: set[int] = set()
        self._new_frame_type = int(omni.usd.StageRenderingEventType.NEW_FRAME)
        self._event_sub = None
        self._tick_sub = None
        self._read_products = lambda: set()
        """Handles of the products SyntheticData reads; set by :meth:`attach`."""
        self.timeouts = 0

    def attach(self, synthetic_data) -> None:
        """Replace ``synthetic_data``'s post-process tick subscription with the gated one (same order)."""
        if self._tick_sub is not None:
            return
        private = ("_post_process_graph_tick", "_post_process_graph_tick_sub", "_render_product_var_activations")
        if not all(hasattr(synthetic_data, name) for name in private):
            logger.warning(
                "[dexbench] omni.syntheticdata has no %s (the barrier is written against 0.6.17); "
                "SyntheticData's post-process tick is left ungated",
                " / ".join(private),
            )
            return

        def read_products() -> set[int]:
            return {
                PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
                for path, render_vars in synthetic_data._render_product_var_activations.items()
                if render_vars
            }

        self._read_products = read_products
        self._event_sub = omni.usd.get_context().get_rendering_event_stream().create_subscription_to_pop(
            self._on_rendering_event, order=NEW_FRAME_SUBSCRIPTION_ORDER, name="[dexbench] SD frame barrier"
        )
        tick = synthetic_data._post_process_graph_tick
        order = synthetic_data.post_process_graph_tick_order()

        def gated_tick(event):
            self._wait_for_frames()
            tick(event)

        self._tick_sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.kit.app.GLOBAL_EVENT_UPDATE,
            on_event=gated_tick,
            order=order,
            observer_name="[omni.syntheticdata] PostProcessGraph Tick (dexbench frame barrier)",
        )
        synthetic_data._post_process_graph_tick_sub = self._tick_sub

    def _on_rendering_event(self, event) -> None:
        if event.type != self._new_frame_type:
            return
        product = int(event.payload["product_path_handle"])
        with self._cond:
            self._delivered[product] = self._delivered.get(product, 0) + 1
            self._cond.notify_all()

    def _wait_for_frames(self) -> None:
        with self._cond:
            delivered = self._delivered
            missing = {p for p in self._expected & self._read_products() if not delivered.get(p)}
            if missing:
                deadline = time.monotonic() + self.timeout_s
                while missing:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        self.timeouts += 1
                        for product in missing - self._silent_reported:
                            logger.warning(
                                "[dexbench] render product %d delivered no new_frame within %.1f s; "
                                "no longer waiting for it",
                                product,
                                self.timeout_s,
                            )
                        self._silent_reported |= missing
                        break
                    self._cond.wait(left)
                    missing = {p for p in missing if not delivered.get(p)}
            self._expected = {p for p, n in delivered.items() if n} & self._read_products()
            self._silent_reported -= self._expected
            self._delivered = {}


_BARRIER: SdFrameBarrier | None = None
_ENABLE_HOOK = None


def install_sd_frame_barrier() -> None:
    """Attach the barrier to SyntheticData as soon as ``omni.syntheticdata`` is enabled (idempotent)."""
    global _BARRIER, _ENABLE_HOOK
    if _ENABLE_HOOK is not None:
        return

    def on_enable(_ext_id: str) -> None:
        global _BARRIER
        from omni.syntheticdata import SyntheticData

        if _BARRIER is None:
            _BARRIER = SdFrameBarrier()
        _BARRIER.attach(SyntheticData.Get())

    _ENABLE_HOOK = omni.kit.app.get_app().get_extension_manager().subscribe_to_extension_enable(
        on_enable, ext_name="omni.syntheticdata", hook_name="dexbench sd frame barrier"
    )
