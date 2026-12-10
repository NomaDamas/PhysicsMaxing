# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""The assets of a checkout that downloads them from Hugging Face instead of tracking them in Git."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path

ASSETS_LOCK = "reproducibility/assets.lock.json"
"""Pins for a downloaded checkout include ``repo_id`` (dataset), ``revision`` (dataset commit),
``source_assets_tree`` (the source ``assets/`` tree) and ``receipt_sha256`` (the exact receipt bytes)."""

RECEIPT = "asset-upload-manifest.json"
"""The snapshot's receipt, at the dataset's root (``assets/`` after the download)."""

DOWNLOAD_STATE = ".cache"
"""What ``hf download --local-dir`` keeps in ``assets/`` beside the files. It is not part of the snapshot."""

_OBJECT_ID = re.compile(r"[0-9a-f]{40}")


def lock_problems(lock: object) -> list[str]:
    """Why ``lock`` (the parsed ``ASSETS_LOCK``) cannot pin a snapshot."""
    if not isinstance(lock, dict):
        return [f"{ASSETS_LOCK} is not a JSON object"]
    problems = []
    if not isinstance(lock.get("repo_id"), str) or "/" not in lock["repo_id"]:
        problems.append(f"{ASSETS_LOCK}: repo_id must name a Hugging Face dataset, not {lock.get('repo_id')!r}")
    for key, what in (("revision", "the dataset commit"), ("source_assets_tree", "the assets/ tree it was uploaded from")):
        if not _OBJECT_ID.fullmatch(str(lock.get(key, ""))):
            problems.append(f"{ASSETS_LOCK}: {key} must be the full id of {what}, not {lock.get(key)!r}")
    return problems


def parse_lock(text: str) -> dict:
    """``ASSETS_LOCK``'s text as a lock. Raises ValueError when it cannot pin a snapshot."""
    try:
        lock = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{ASSETS_LOCK} is not JSON: {error}") from error
    problems = lock_problems(lock)
    if problems:
        raise ValueError("; ".join(problems))
    return lock


def read_lock(root: str | Path) -> dict | None:
    """The lock of the checkout at ``root``, or None when the checkout tracks ``assets/`` in Git."""
    path = Path(root) / ASSETS_LOCK
    return parse_lock(path.read_text()) if path.is_file() else None


def locked_assets_tree(text: str | None) -> str | None:
    """The assets pin a lock's text names (``source_assets_tree``), or None for no text or an invalid lock."""
    try:
        return parse_lock(text)["source_assets_tree"] if text else None
    except ValueError:
        return None


def restore_command(root: str | Path, include: str | None = None) -> str:
    """The host command that installs the asset files under ``include`` (a glob relative to ``assets/``; every
    asset when None) in the checkout at ``root``."""
    if (Path(root) / ASSETS_LOCK).is_file():
        return "./scripts/download_assets.sh" + (f' --include "{include}"' if include else "")
    return f'git lfs pull --include="assets/{include or "**"}" --exclude=""'


def _validate_receipt_location(assets: Path) -> None:
    if assets.is_symlink():
        raise ValueError("assets/ is a symbolic link. Place the snapshot in a real assets/ directory "
                         "or bind-mount its directory at assets/.")
    if (assets / RECEIPT).is_symlink():
        raise ValueError(f"assets/{RECEIPT} is a symbolic link. Replace it with the receipt from the pinned snapshot.")


def validate_download_directory(assets: Path) -> None:
    """hf writes both the receipt and local cache state before it downloads any payload."""
    cache = assets / DOWNLOAD_STATE
    _validate_receipt_location(assets)
    if cache.is_symlink():
        raise ValueError(f"download cache is a symbolic link: {cache}")
    for path in cache.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"download cache contains a symbolic link: {path}")


class ReceiptDownloadRequired(ValueError):
    """The local receipt is missing, unreadable or differs from the bytes pinned by the lock."""


def read_receipt(assets_dir: str | Path, lock: dict) -> dict:
    """Read the exact receipt bytes pinned by the checkout before using their file records."""
    root = Path(assets_dir)
    _validate_receipt_location(root)
    try:
        data = (root / RECEIPT).read_bytes()
    except OSError as error:
        raise ReceiptDownloadRequired(f"assets/{RECEIPT} is missing or unreadable: the download did not finish") from error
    if not lock.get("receipt_sha256"):
        raise ValueError(f"{ASSETS_LOCK} has no receipt_sha256 for this snapshot")
    if hashlib.sha256(data).hexdigest() != lock["receipt_sha256"]:
        raise ReceiptDownloadRequired(f"assets/{RECEIPT}: SHA-256 differs from the checkout's lock")
    receipt = json.loads(data)
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), list):
        raise ValueError(f"assets/{RECEIPT} must contain a files list")
    resolved_root = root.resolve()
    for entry in receipt["files"]:
        name = entry["path"]
        relative = Path(name)
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or relative.as_posix() != name or relative.parts[0] in {DOWNLOAD_STATE, RECEIPT}):
            raise ValueError(f"invalid asset path in {RECEIPT}: {name!r}")
        path = root / relative
        if path.resolve() != resolved_root / relative:
            raise ValueError(f"asset path contains a symbolic link: {name}. Replace the link with the snapshot file "
                             "or directory at that path.")
    return receipt


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_files(receipt: dict) -> list[str]:
    """The files that the snapshot stores in Git, not LFS (``"storage": "git"`` in the receipt): the indexes, reference
    views, sidecars and documents, about 7 MB. A Git checkout of ``assets/`` holds them before any LFS download, and
    asset registration reads some of them for every package (``env/scene_bundle_index.json``, the reference views),
    so a partial download installs them all."""
    return [entry["path"] for entry in receipt.get("files", ()) if entry.get("storage") == "git"]


def selected_files(receipt: dict, include=()) -> list[dict]:
    """The receipt's file records that a download of ``include`` (globs relative to ``assets/``, as ``hf download
    --include`` takes them) installs: the files they match and the ``shared_files``; all of them when it is empty."""
    shared = set(shared_files(receipt)) if include else set()
    return [entry for entry in receipt.get("files", ())
            if not include or entry["path"] in shared
            or any(fnmatch.fnmatchcase(entry["path"], pattern) for pattern in include)]


def _mismatch(path: Path, entry: dict) -> str | None:
    """How the file at ``path`` differs from the receipt's record ``entry`` of it, or None when it does not."""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["size"]:
        return f"{path.stat().st_size} bytes, the snapshot has {entry['size']}"
    if _sha256(path) != entry["sha256"]:
        return "SHA-256 differs from the snapshot's"
    return None


def file_mismatches(assets_dir: str | Path, receipt: dict, include=()) -> list[str]:
    """Each file of the snapshot (of ``selected_files``) that ``assets_dir`` does not hold as the receipt records it:
    missing, or another size or SHA-256."""
    root = Path(assets_dir)
    return [f"{entry['path']}: {reason}" for entry in selected_files(receipt, include)
            if (reason := _mismatch(root / entry["path"], entry)) is not None]


def changed_files(assets_dir: str | Path, receipt: dict, include=()) -> list[str]:
    """The files of ``selected_files`` that ``assets_dir`` holds with another size or SHA-256 than the receipt records.
    ``hf download --local-dir`` does not download such a file again when its modification time is not newer than its
    own record of the download (an edited copy restored with ``cp -p``, ``rsync -t`` or ``tar``), so
    ``download_assets.sh`` explicitly requests a fresh copy."""
    root = Path(assets_dir)
    return [entry["path"] for entry in selected_files(receipt, include)
            if (root / entry["path"]).is_file() and _mismatch(root / entry["path"], entry) is not None]


def extra_files(assets_dir: str | Path, receipt: dict) -> list[str]:
    """Files in ``assets_dir`` that the snapshot does not have: left by an earlier snapshot, or added by hand."""
    root = Path(assets_dir)
    known = {entry["path"] for entry in receipt.get("files", ())} | {RECEIPT}
    return sorted(relative for relative in (path.relative_to(root).as_posix() for path in root.rglob("*")
                                            if path.is_file() or path.is_symlink())
                  if relative not in known and relative.split("/", 1)[0] != DOWNLOAD_STATE)


def receipt_identity_problems(receipt: dict, lock: dict) -> list[str]:
    """Compare the publication destination and source tree before using its file list."""
    problems = []
    if receipt.get("repository") != lock["repo_id"]:
        problems.append(f"assets/ is a snapshot of {receipt.get('repository')!r}, not {lock['repo_id']}")
    if receipt.get("source_assets_tree") != lock["source_assets_tree"]:
        problems.append(f"assets/ was uploaded from assets tree {receipt.get('source_assets_tree')}, "
                        f"not {lock['source_assets_tree']}: download {lock['repo_id']}@{lock['revision']}")
    return problems


def _snapshot_file_problems(assets_dir: str | Path, lock: dict, include=()) -> list[str]:
    try:
        receipt = read_receipt(assets_dir, lock)
    except ReceiptDownloadRequired as error:
        return [str(error)]
    problems = receipt_identity_problems(receipt, lock)
    problems += file_mismatches(assets_dir, receipt, include)
    if not include:
        problems += [f"{relative}: not in the snapshot" for relative in extra_files(assets_dir, receipt)]
    return problems


def snapshot_problems(assets_dir: str | Path, lock: dict, include=()) -> list[str]:
    """Why ``assets_dir`` is not the snapshot ``lock`` pins: no receipt, a receipt of another dataset or tree, a file
    that differs (``file_mismatches``), and, for the whole snapshot (no ``include``), a file it does not have."""
    try:
        return _snapshot_file_problems(assets_dir, lock, include)
    except ValueError as error:
        return [str(error)]


def checkout_problems(root: str | Path) -> list[str]:
    """Why the ``assets/`` of the checkout at ``root`` is not the whole snapshot its lock pins (``snapshot_problems``):
    a file changed, added or deleted after the download, or a partial download. Git does not track these assets, so
    ``git status`` does not see them. Empty for a checkout that tracks ``assets/`` in Git: ``git status`` sees those."""
    lock = read_lock(root)
    return snapshot_problems(Path(root) / "assets", lock) if lock is not None else []


def require_submission_snapshot(root: str | Path) -> None:
    """Report a layout error directly. Downloading can repair missing or mismatched snapshot files."""
    lock = read_lock(root)
    if lock is None:
        return
    problems = _snapshot_file_problems(Path(root) / "assets", lock)
    if problems:
        count = f"{len(problems)} problem{'s' if len(problems) > 1 else ''}"
        raise ValueError(f"a submission requires the whole asset snapshot, unchanged ({count}, e.g. "
                         f"{problems[0]}); run {restore_command(root)} --prune")
