# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import warp as wp

from examples.multiphysics.revo3_ycb_tactile_grasp import assets
from examples.multiphysics.revo3_ycb_tactile_grasp import example_revo3_ycb_tactile_grasp as sample


def test_pinned_source_and_offline_reuse(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    files = ("src/revo3_grasp/sim.py", "assets/revo3/hand/links.npz", "README.md", "docs/demo.mp4")
    for name in files:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
    sha = git("rev-parse", "HEAD")
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as bundle:
        for name in files:
            bundle.write(repo / name, f"repo-{sha}/{name}")
    monkeypatch.setattr(assets, "REVISION", sha)
    monkeypatch.setattr(assets, "ARCHIVE_URL", archive.as_uri())
    monkeypatch.setenv("NEWTON_CACHE_PATH", str(tmp_path / "cache"))
    monkeypatch.delenv("REVO3_GRASP_SOURCE", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("revo3_grasp", "vbd_tactile"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    with pytest.raises(ValueError, match="checksum"):
        assets.prepare_source()
    assert not (tmp_path / "cache" / "revo3-ycb-tactile-grasp" / sha).exists()
    monkeypatch.setattr(assets, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    root = assets.prepare_source()
    assert root.name == sha and root != repo
    assert sys.path[0] == str(root / "src")
    assert not (root / "docs").exists()
    assert (root / "README.md").is_file()  # Keep upstream attribution alongside the cached runtime.
    archive.unlink()  # No network or Git needed for subsequent runs of the verified archive.
    assert assets.prepare_source() == root
    monkeypatch.setenv("REVO3_GRASP_SOURCE", str(repo))
    assert assets.prepare_source() == repo
    monkeypatch.setattr(assets, "REVISION", "0" * 40)
    with pytest.raises(ValueError, match="revision"):
        assets.prepare_source(repo)


def test_default_cli_and_all_six_object_choices():
    parser = sample.Example.create_parser()
    defaults = parser.parse_args([])
    assert defaults.object == "013_apple" and defaults.num_frames == 81
    assert len(set(assets.OBJECTS)) == 6
    for object_id in assets.OBJECTS:
        assert parser.parse_args(["--object", object_id]).object == object_id


def test_bad_source_rejected_by_parser(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        sample.Example.create_parser().parse_args(["--original-assets", str(tmp_path)])
    assert exc.value.code == 2
    assert "--original-assets" in capsys.readouterr().err


def test_cpu_rejected_before_asset_download(monkeypatch):
    monkeypatch.setattr(sample, "prepare_source", lambda *_: pytest.fail("CPU rejection should not fetch assets"))
    with pytest.raises(ValueError, match="CUDA|GPU"):
        sample.Example(None, sample.Example.create_parser().parse_args(["--device", "cpu"]))


@pytest.mark.cuda
def test_default_selects_gpu_even_in_cpu_scope(cuda_device, monkeypatch):
    monkeypatch.setattr(sample, "prepare_source", lambda *_: None)
    monkeypatch.setattr(sample, "Grasp", lambda obj, device: SimpleNamespace(session=None, device=device))
    with wp.ScopedDevice("cpu"):
        example = sample.Example(None, sample.Example.create_parser().parse_args([]))
    assert example.grasp.device == "cuda:0"
