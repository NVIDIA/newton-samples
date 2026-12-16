# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate a user-provided TabeChef checkout without importing its native runtime."""

import argparse
import os
import subprocess
from pathlib import Path

REVISION = "d16c749500a071e7f43db6ad4172310e138346f7"


def _check(root, handoff_only):
    required = (
        "runtime/assets/objects/skill_task/hinged_box/object.usd"
        if handoff_only
        else "runtime/scripts/verify_episode.py"
    )
    if not (root / required).is_file():
        raise ValueError(f"Missing {required} in {root}; provide the original TabeChef checkout.")
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError(f"Expected TabeChef revision {REVISION} at {root}.")
    return root


def prepare_source(path=None, *, handoff_only=False):
    supplied = path or os.environ.get("TABECHEF_SOURCE")
    if supplied:
        return _check(Path(supplied).expanduser().resolve(), handoff_only)

    user_cache = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME") or Path.home() / ".cache"
    parent = Path(os.environ.get("NEWTON_CACHE_PATH") or Path(user_cache) / "newton").resolve() / "tabechef"
    for name in [REVISION, f"handoff-{REVISION}"] if handoff_only else [REVISION]:
        if (parent / name).is_dir():
            return _check(parent / name, handoff_only)
    raise ValueError("Provide a pinned TabeChef checkout with --original-assets or TABECHEF_SOURCE.")


def handoff_source(value):
    try:
        return prepare_source(value, handoff_only=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
