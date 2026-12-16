# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate or fetch the matching original solver, meshes and grasp plans as one unit."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "cf555642878f3e4b0c7864fde86a3fd547f01c84"
ARCHIVE_URL = f"https://api.github.com/repos/DavidLXu/revo3-ycb-tactile-grasp/zipball/{REVISION}"
ARCHIVE_SHA256 = "a52c6ffd4d61ddb09622d3c2e34bc9fd16dd901802abe54925f831939bcde452"
OBJECTS = ("013_apple", "017_orange", "011_banana", "005_tomato_soup_can", "025_mug", "006_mustard_bottle")


def source_directory(value):
    path = Path(value).expanduser()
    if not (path / "src/revo3_grasp/sim.py").is_file() or not (path / "assets/revo3/hand/links.npz").is_file():
        raise argparse.ArgumentTypeError(f"expected the original revo3-ycb-tactile-grasp checkout at {path}")
    return path.resolve()


def _cached_source():
    user_cache = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME") or Path.home() / ".cache"
    cache = Path(os.environ.get("NEWTON_CACHE_PATH") or Path(user_cache) / "newton") / "revo3-ycb-tactile-grasp"
    root = (cache / REVISION).resolve()
    if root.is_dir():
        return root
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "source.zip"
        with urlopen(ARCHIVE_URL, timeout=60) as response, archive.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != ARCHIVE_SHA256:
                raise ValueError("Revo3 source archive checksum mismatch")
        with ZipFile(archive) as bundle:
            prefix = bundle.namelist()[0].split("/")[0]
            runtime = (f"{prefix}/assets/", f"{prefix}/src/")
            bundle.extractall(
                tmp, (n for n in bundle.namelist() if n.startswith(runtime) or n == f"{prefix}/README.md")
            )
        source = Path(tmp) / prefix
        (source / ".archive-sha256").write_text(ARCHIVE_SHA256, encoding="ascii")
        try:
            source.rename(root)
        except OSError:
            if not root.is_dir():  # Another first run may have already published the checkout.
                raise
    return root


def prepare_source(path=None):
    """Return the checkout root and expose its two Python packages without pip-installing them."""
    supplied = path or os.environ.get("REVO3_GRASP_SOURCE")
    root = source_directory(supplied or _cached_source())
    src = root / "src"
    stamp = root / ".archive-sha256"
    if stamp.is_file():
        verified = stamp.read_text(encoding="ascii") == ARCHIVE_SHA256
    else:
        # Also accept explicit Git checkouts and caches created by the old downloader.
        verified = (root / ".git").exists() and subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip() == REVISION
    if not verified:
        raise ValueError(f"Expected revo3-ycb-tactile-grasp revision {REVISION} at {root}")
    for package in ("revo3_grasp", "vbd_tactile"):
        loaded = sys.modules.get(package)
        if loaded is not None and Path(loaded.__file__).resolve().parent != src / package:
            raise RuntimeError(f"{package} already loaded from a different checkout; start a fresh process")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return root
