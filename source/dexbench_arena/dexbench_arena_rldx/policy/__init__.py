# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Select the native serving API installed alongside the RLDX policy."""

from importlib import import_module


def native_serving():
    """Return the serving module and options needed by its client constructor."""
    try:
        return import_module("rldx.serving.server"), {}
    except ModuleNotFoundError as error:
        if error.name not in {"rldx", "rldx.serving", "rldx.serving.server"}:
            raise
    return import_module("rldx.policy.server_client"), {"strict": False}
