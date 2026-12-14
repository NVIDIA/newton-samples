# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys

import pytest

from examples.multiphysics.revo3_ycb_tactile_grasp import assets
from examples.multiphysics.revo3_ycb_tactile_grasp.example_revo3_ycb_tactile_grasp import Example


def test_pinned_source_and_offline_reuse(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    for name in ("src/revo3_grasp/sim.py", "assets/revo3/hand/links.npz"):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
    sha = git("rev-parse", "HEAD")
    monkeypatch.setattr(assets, "REVISION", sha)
    monkeypatch.setattr(assets, "UPSTREAM", str(repo))
    monkeypatch.setenv("NEWTON_CACHE_PATH", str(tmp_path / "cache"))
    monkeypatch.delenv("REVO3_GRASP_SOURCE", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("revo3_grasp", "vbd_tactile"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    root = assets.prepare_source()
    assert root.name == sha and root != repo
    assert sys.path[0] == str(root / "src")
    monkeypatch.setattr(assets, "UPSTREAM", str(tmp_path / "no-network"))
    assert assets.prepare_source() == root
    monkeypatch.setenv("REVO3_GRASP_SOURCE", str(repo))
    assert assets.prepare_source() == repo
    monkeypatch.setattr(assets, "REVISION", "0" * 40)
    with pytest.raises(ValueError, match="revision"):
        assets.prepare_source(repo)


def test_default_cli_and_all_six_object_choices():
    parser = Example.create_parser()
    defaults = parser.parse_args([])
    assert defaults.object == "013_apple" and defaults.num_frames == 81
    assert len(set(assets.OBJECTS)) == 6
    for object_id in assets.OBJECTS:
        assert parser.parse_args(["--object", object_id]).object == object_id
