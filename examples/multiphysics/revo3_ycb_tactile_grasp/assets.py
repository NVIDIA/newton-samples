# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate or fetch the matching original solver, meshes and grasp plans as one unit."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

UPSTREAM = "https://github.com/DavidLXu/revo3-ycb-tactile-grasp.git"
REVISION = "cf555642878f3e4b0c7864fde86a3fd547f01c84"
OBJECTS = ("013_apple", "017_orange", "011_banana", "005_tomato_soup_can", "025_mug", "006_mustard_bottle")


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _checkout(cache):
    root = cache / REVISION
    if not root.exists():
        cache.mkdir(parents=True, exist_ok=True)
        # Publish only a complete checkout. Two simultaneous first runs can share the winner.
        with TemporaryDirectory(dir=cache) as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            _git(source, "init", "--quiet")
            _git(source, "fetch", "--quiet", "--depth=1", UPSTREAM, REVISION)
            _git(source, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            try:
                source.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
    return root


def prepare_source(path=None):
    """Return the checkout root and expose its two Python packages without pip-installing them."""
    supplied = path or os.environ.get("REVO3_GRASP_SOURCE")
    if supplied:
        root = Path(supplied).expanduser().resolve()
    else:
        user_cache = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME") or Path.home() / ".cache"
        cache = Path(os.environ.get("NEWTON_CACHE_PATH") or Path(user_cache) / "newton")
        root = _checkout(cache / "revo3-ycb-tactile-grasp").resolve()
    src = root / "src"
    if not (src / "revo3_grasp/sim.py").is_file() or not (root / "assets/revo3/hand/links.npz").is_file():
        raise ValueError(f"Expected the original revo3-ycb-tactile-grasp checkout at {root}")
    if _git(root, "rev-parse", "HEAD") != REVISION:
        raise ValueError(f"Expected revo3-ycb-tactile-grasp revision {REVISION} at {root}")
    for package in ("revo3_grasp", "vbd_tactile"):
        loaded = sys.modules.get(package)
        if loaded is not None and Path(loaded.__file__).resolve().parent != src / package:
            raise RuntimeError(f"{package} already loaded from a different checkout; start a fresh process")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return root
