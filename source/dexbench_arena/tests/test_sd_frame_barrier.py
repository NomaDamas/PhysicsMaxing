# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""The SyntheticData frame barrier holds the post-process tick until a late render product's new_frame arrives."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types

import pytest

NEW_FRAME = 7


class _Stream:
    def __init__(self):
        self.subs = []

    def create_subscription_to_pop(self, fn, order=0, name=""):
        self.subs.append(fn)
        return object()

    def deliver(self, product):
        event = types.SimpleNamespace(type=NEW_FRAME, payload={"product_path_handle": product})
        for fn in self.subs:
            fn(event)


class _Dispatcher:
    def __init__(self):
        self.observers = []

    def observe_event(self, event_name, on_event, order, observer_name):
        self.observers.append(on_event)
        return types.SimpleNamespace(on_event=on_event)


@pytest.fixture
def barrier_module(monkeypatch):
    stream, dispatcher = _Stream(), _Dispatcher()
    carb = types.ModuleType("carb")
    carb.eventdispatcher = types.SimpleNamespace(get_eventdispatcher=lambda: dispatcher)
    omni = types.ModuleType("omni")
    omni.usd = types.SimpleNamespace(
        StageRenderingEventType=types.SimpleNamespace(NEW_FRAME=NEW_FRAME),
        get_context=lambda: types.SimpleNamespace(get_rendering_event_stream=lambda: stream),
    )
    omni.kit = types.SimpleNamespace(app=types.SimpleNamespace(GLOBAL_EVENT_UPDATE="update", get_app=None))
    pxr = types.ModuleType("pxr")
    pxr.Sdf = types.SimpleNamespace(Path=str)
    pxr.PhysicsSchemaTools = types.SimpleNamespace(sdfPathToInt=lambda path: int(path.rsplit("/", 1)[1]))
    for name, module in {
        "carb": carb,
        "carb.eventdispatcher": carb.eventdispatcher,
        "omni": omni,
        "omni.usd": omni.usd,
        "omni.kit": omni.kit,
        "omni.kit.app": omni.kit.app,
        "pxr": pxr,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "dexbench_arena.sd_frame_barrier", raising=False)
    module = importlib.import_module("dexbench_arena.sd_frame_barrier")
    yield module, stream, dispatcher
    sys.modules.pop("dexbench_arena.sd_frame_barrier", None)


def _attached(module, stream, dispatcher, timeout_s=2.0):
    ticks = []
    synthetic_data = types.SimpleNamespace(
        _post_process_graph_tick=lambda event: ticks.append(set(seen)),
        _post_process_graph_tick_sub=object(),
        post_process_graph_tick_order=lambda: 1001,
        _render_product_var_activations={"/rp/1": {"rgb": [1, True]}, "/rp/2": {"depth": [1, True]}, "/rp/4": {}},
    )
    seen: set[int] = set()
    stream.subs.append(lambda e: seen.add(e.payload["product_path_handle"]))
    barrier = module.SdFrameBarrier(timeout_s=timeout_s)
    barrier.attach(synthetic_data)
    barrier.synthetic_data = synthetic_data
    tick = dispatcher.observers[-1]
    return barrier, tick, ticks, seen


def test_tick_waits_for_a_late_product(barrier_module):
    module, stream, dispatcher = barrier_module
    barrier, tick, ticks, seen = _attached(module, stream, dispatcher)
    for product in (1, 2):
        stream.deliver(product)
    tick(None)
    seen.clear()

    stream.deliver(1)
    late = threading.Timer(0.2, stream.deliver, args=(2,))
    late.start()
    started = time.monotonic()
    tick(None)
    late.join()

    assert ticks[-1] == {1, 2}, "SyntheticData evaluated before product 2's frame was queued"
    assert time.monotonic() - started >= 0.15
    assert barrier.timeouts == 0


def test_silent_product_stalls_one_tick_then_is_dropped(barrier_module):
    module, stream, dispatcher = barrier_module
    barrier, tick, ticks, _ = _attached(module, stream, dispatcher, timeout_s=0.2)
    stream.deliver(1)
    stream.deliver(2)
    tick(None)

    stream.deliver(1)
    tick(None)
    assert barrier.timeouts == 1
    stream.deliver(1)
    started = time.monotonic()
    tick(None)
    assert time.monotonic() - started < 0.1 and barrier.timeouts == 1


def test_a_product_synthetic_data_does_not_read_is_never_waited_for(barrier_module):
    """The Kit viewport's texture (here product 3) delivers frames, but no annotator reads it, and its frame
    cannot arrive while the tick holds the main thread: waiting for it stalled every update by timeout_s."""
    module, stream, dispatcher = barrier_module
    barrier, tick, ticks, _ = _attached(module, stream, dispatcher, timeout_s=0.5)
    for product in (1, 3, 4):
        stream.deliver(product)
    tick(None)

    stream.deliver(1)
    started = time.monotonic()
    tick(None)
    assert time.monotonic() - started < 0.1
    assert barrier.timeouts == 0


def test_a_product_synthetic_data_stopped_reading_is_not_waited_for(barrier_module):
    """Closing the stage at an environment rebuild resets SyntheticData's activations; the tick after it must not
    wait timeout_s for the cameras of the closed stage."""
    module, stream, dispatcher = barrier_module
    barrier, tick, ticks, _ = _attached(module, stream, dispatcher, timeout_s=0.5)
    stream.deliver(1)
    tick(None)

    barrier.synthetic_data._render_product_var_activations.clear()
    started = time.monotonic()
    tick(None)
    assert time.monotonic() - started < 0.1
    assert barrier.timeouts == 0
