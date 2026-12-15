#!/usr/bin/env python3
# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for scripts/teleop/record_demos.py."""

from dexbench_arena.script_launcher import run_upstream_imitation_script


if __name__ == "__main__":
    run_upstream_imitation_script("record_demos.py")
