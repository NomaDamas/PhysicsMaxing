#!/usr/bin/env python3
# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Check or repair a closed teleoperation recording’s sidecar verdicts or collection-row map."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/dexbench_arena"))
from dexbench_arena.evaluation.artifacts import file_sha256, jsonl_bytes, publish_new, read_jsonl
from dexbench_arena.recording.rerecord_metadata import episode_records_path

STAMP = "dexbench_teleop_verdict_migration_v1"
COLLECTION_STAMP = "dexbench_collection_demo_rows_migration_v1"


def saved_verdict(data, name: str, length: int) -> bool:
    demo = data[name]
    if not isinstance(demo, h5py.Group) or "actions" not in demo:
        raise ValueError(f"{name}: missing recorded actions")
    actions = demo["actions"]
    if not isinstance(actions, h5py.Dataset) or not actions.shape or actions.shape[0] != length:
        raise ValueError(f"{name}: action sample count disagrees with the episode row ({length})")
    if demo.attrs.get("num_samples") != length:
        raise ValueError(f"{name}: num_samples disagrees with the episode row ({length})")
    success = demo.attrs.get("success")
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError(f"{name}: missing or non-boolean HDF5 success")
    return bool(success)


def migrate(recording: Path, output: Path | None) -> list[str]:
    sidecar = episode_records_path(recording)
    digest, rows = read_jsonl(sidecar)
    if not rows:
        raise ValueError(f"{sidecar}: empty episode log")
    changes = []
    with h5py.File(recording, "r") as handle:
        data = handle["data"]
        saved_count = 0
        success_count = 0
        matches_legacy_order = True
        renamed = False
        previous_episode = -1
        for line, row in enumerate(rows, 1):
            if not isinstance(row, dict) or row.get("job_name") != "record_demos" or row.get("env_id") != 0:
                raise ValueError(f"row {line}: expected a single-environment record_demos session")
            if output is not None and STAMP in row:
                raise ValueError(f"row {line}: sidecar already migrated")
            episode = row.get("episode_in_env")
            length = row.get("episode_length")
            if type(episode) is not int or episode <= previous_episode or type(length) is not int or length < 0:
                raise ValueError(f"row {line}: invalid episode index, order or length")
            previous_episode = episode
            if "exported_demo" not in row or "success" not in row:
                raise ValueError(f"row {line}: missing exported_demo or success")
            if row["success"] is not None and type(row["success"]) is not bool:
                raise ValueError(f"row {line}: expected a boolean or null success")
            original_name = row["exported_demo"]
            name = original_name
            verdict = None
            if name is not None:
                name = f"demo_{saved_count}"
                if name not in data:
                    raise ValueError(f"row {line}: missing HDF5 group {name}")
                verdict = saved_verdict(data, name, length)
                reset = data[name].attrs.get("operator_reset", False)
                on_reset = isinstance(reset, (bool, np.bool_)) and bool(reset)
                legacy_name = name if on_reset else f"demo_{success_count}"
                if (not on_reset and not verdict) or original_name != legacy_name:
                    matches_legacy_order = False
                if original_name != name:
                    renamed = True
                saved_count += 1
                success_count += verdict
            elif row["success"] is True:
                raise ValueError(f"row {line}: recorded success without a demo reference")
            if original_name != name or row["success"] is not verdict:
                changes.append(f"row {line}: {(original_name, row['success'])!r} -> {(name, verdict)!r}")
                row.update(exported_demo=name, success=verdict)
        if len(data) != saved_count:
            raise ValueError(f"Expected a row for each of the {len(data)} HDF5 demos, found {saved_count}")
        if renamed:
            complete_log = all(row["episode_in_env"] == i for i, row in enumerate(rows))
            if not complete_log or not matches_legacy_order:
                raise ValueError("Demo references do not match a complete native reset-and-success session")
        if output is not None:
            if not changes:
                raise ValueError("Sidecar already agrees with the recording")
            if file_sha256(sidecar) != digest:
                raise ValueError("Sidecar changed during validation")
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            rows[0][STAMP] = {"source_sidecar_sha256": digest}
            if not publish_new(output, jsonl_bytes(rows)):
                raise FileExistsError(f"Output already exists: {output}")
    return changes


def collection_row_repair(data):
    """Recognize the old single-file writer: successful groups were keyed by success ordinal."""
    if COLLECTION_STAMP in data.attrs:
        raise ValueError("Collection rows already migrated")
    env_args = json.loads(data.attrs["env_args"])
    if not isinstance(env_args, dict) or not isinstance(env_args.get("dexbench_collection_rows"), dict):
        raise ValueError("Missing collection rows metadata")
    collection = env_args["dexbench_collection_rows"]
    original = collection["demo_rows"]
    row_count = collection["rows"]
    if not isinstance(original, dict) or type(row_count) is not int or row_count < 1:
        raise ValueError("Invalid collection rows metadata")
    if any(type(row) is not int or not 0 <= row < row_count for row in original.values()):
        raise ValueError("Collection row outside the recorded row set")
    successes = []
    for index in range(len(data)):
        name = f"demo_{index}"
        if name not in data:
            raise ValueError("Expected sequential native recording groups")
        demo = data[name]
        if not isinstance(demo, h5py.Group):
            raise ValueError(f"{name}: expected a demo group")
        length = demo.attrs.get("num_samples")
        if not isinstance(length, (int, np.integer)) or length < 1:
            raise ValueError(f"{name}: collection-row repair requires a positive num_samples, got {length!r}")
        if saved_verdict(data, name, int(length)):
            successes.append(name)
        else:
            reset = demo.attrs.get("operator_reset")
            if not isinstance(reset, (bool, np.bool_)) or not reset:
                raise ValueError(f"{name}: failed demo without a saved operator reset")
    if set(original) == set(successes):
        raise ValueError("Collection rows already agree with successful demos")
    ordinal_names = [f"demo_{i}" for i in range(len(successes))]
    if set(original) != set(ordinal_names):
        raise ValueError("Collection map does not match the legacy success ordinals")
    corrected = {name: original[old] for old, name in zip(ordinal_names, successes, strict=True)}
    return env_args, corrected


def migrate_collection_rows(recording: Path, output: Path | None) -> list[str]:
    with h5py.File(recording, "r") as handle:
        env_args, corrected = collection_row_repair(handle["data"])
        original = env_args["dexbench_collection_rows"]["demo_rows"]
        changes = []
        for index, (name, row) in enumerate(corrected.items()):
            old_name = f"demo_{index}"
            if old_name != name:
                changes.append(f"collection row {row}: {old_name} -> {name}")
        if output is not None:
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as folder:
                copy = Path(folder) / "recording.hdf5"
                shutil.copyfile(recording, copy)
                with h5py.File(copy, "r+") as repaired:
                    data = repaired["data"]
                    env_args["dexbench_collection_rows"]["demo_rows"] = corrected
                    data.attrs["env_args"] = json.dumps(env_args)
                    data.attrs[COLLECTION_STAMP] = json.dumps(original)
                os.link(copy, output)
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="closed HDF5 recording (sidecar mode also reads the adjacent <stem>.episodes.jsonl)")
    parser.add_argument("--output", type=Path, help="publish the repaired JSONL or HDF5 at a new path (default: report only)")
    parser.add_argument("--collection-rows", action="store_true",
                        help="repair the HDF5 collection row map after a saved reset (default: sidecar verdicts)")
    args = parser.parse_args()
    try:
        changes = (migrate_collection_rows if args.collection_rows else migrate)(args.recording, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    for change in changes:
        print(change)
    label = "collection mapping(s)" if args.collection_rows else "episode row(s)"
    print(f"{len(changes)} {label} differ")
    if args.output:
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
