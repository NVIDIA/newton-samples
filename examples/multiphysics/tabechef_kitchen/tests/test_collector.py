# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.multiphysics.tabechef_kitchen import collector


def test_list_without_assets(monkeypatch, capsys):
    # Not even the source-preparation module should be needed to list the tasks.
    monkeypatch.setitem(sys.modules, f"{collector.__package__}.assets", None)
    assert collector.main(["--list", "--original-assets", "/nonexistent"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "banana_mpm_franka",
        "scoop_soup",
        "open_box",
        "pour_tea",
        "gentle_grasp",
        "clean_bowl",
    ]


@pytest.mark.parametrize(
    "args",
    [[], ["unknown"], ["all", "open_box"], ["open_box", "open_box"], ["open_box", "--seed", "-1"]]
    + [[task, "--seed", "4"] for task in ("scoop_soup", "pour_tea", "all")],
)
def test_invalid_selection_rejected_before_fetch(args, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, f"{collector.__package__}.assets", None)
    with pytest.raises(SystemExit) as error:
        collector.main(args)
    assert error.value.code == 2
    message = "nonnegative seed" if "--seed" in args else "Choose distinct tasks"
    assert message in capsys.readouterr().err


def test_existing_output_is_never_reused(tmp_path):
    log = tmp_path / "collector.log"
    log.write_text("original failed attempt")
    for output in (tmp_path, log):
        with pytest.raises(FileExistsError, match="Choose a new run directory"):
            collector.collect("all", output=output)
    assert log.read_text() == "original failed attempt"


@pytest.mark.skipif(os.name == "nt", reason="Requires unprivileged POSIX symlinks")
def test_dangling_output_symlink_is_not_followed(tmp_path):
    target = tmp_path / "missing"
    output = tmp_path / "output"
    output.symlink_to(target)
    with pytest.raises(FileExistsError):
        collector.collect("open_box", output=output)
    assert not target.exists()


def test_rejected_source_never_launches(tmp_path, monkeypatch, capsys):
    def reject(path):
        assert path == tmp_path
        raise RuntimeError("Not the pinned revision")

    monkeypatch.setitem(sys.modules, f"{collector.__package__}.assets", SimpleNamespace(prepare_source=reject))
    with pytest.raises(SystemExit) as error:
        collector.main(["open_box", "--original-assets", str(tmp_path)])
    assert error.value.code == 2
    assert "Not the pinned revision" in capsys.readouterr().err


@pytest.fixture
def verified_root(tmp_path, monkeypatch):
    root = tmp_path / "verified source"
    root.mkdir()
    paths = []

    def prepare_source(path):
        paths.append(path)
        return root

    monkeypatch.setitem(sys.modules, f"{collector.__package__}.assets", SimpleNamespace(prepare_source=prepare_source))
    return root, paths


def test_missing_setup_points_to_native_install(verified_root, tmp_path, capsys):
    root, paths = verified_root
    output = tmp_path / "unused"
    with pytest.raises(SystemExit) as error:
        collector.main(["banana_mpm_franka", "--output", str(output)])
    assert error.value.code == 2
    assert str(root / "install.sh") in capsys.readouterr().err
    assert paths == [None]
    assert not output.exists()


@pytest.fixture
def native_stub(verified_root):
    if os.name == "nt":
        pytest.skip("Native TabeChef runs on Linux with a POSIX venv")
    root, paths = verified_root
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (root / "collect").write_text(
        """\
import json, os, sys
from pathlib import Path
env = {k: os.environ.get(k) for k in ("PATH", "UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME",
                                     "LD_LIBRARY_PATH", "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES")}
Path("call.json").write_text(json.dumps([sys.executable, sys.argv[1:], env]))
if "--output" in sys.argv:
    run = Path(sys.argv[sys.argv.index("--output") + 1])
    run.mkdir(parents=True, exist_ok=False)
    (run / "attempt.json").write_text('{"passed":false}')
sys.exit(int(os.environ["STUB_EXIT"]))
"""
    )
    return root, paths


def test_native_arguments_environment_and_failure_diagnostics(native_stub, tmp_path, monkeypatch):
    root, paths = native_stub
    monkeypatch.chdir(tmp_path)
    polluted = tmp_path / "outer venv"
    for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "CONDA_PREFIX", "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
        monkeypatch.setenv(key, str(polluted))
    monkeypatch.setenv("PATH", str(polluted / "bin") + os.pathsep + os.defpath)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("STUB_EXIT", "17")
    assert (
        collector.main(
            [
                "all",
                "--original-assets",
                "user checkout",
                "--seed",
                "0",
                "--device",
                "cuda:1",
                "--soup-mode",
                "replay",
                "--output",
                "runs/new attempt",
            ]
        )
        == 17
    )
    assert paths == [Path("user checkout")]
    output = tmp_path / "runs/new attempt"
    python, args, env = json.loads((root / "call.json").read_text())
    assert python == str(root / ".venv/bin/python")
    assert args == [
        "all",
        "--device",
        "cuda:1",
        "--soup-mode",
        "replay",
        "--seed",
        "0",
        "--output",
        str(output),
    ]
    assert env["PATH"].split(os.pathsep)[0] == str(root / ".venv/bin")
    assert str(polluted / "bin") not in env["PATH"].split(os.pathsep)
    for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "CONDA_PREFIX", "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
        assert env[key] is None
    assert env["CUDA_VISIBLE_DEVICES"] == "3,5"
    assert json.loads((output / "attempt.json").read_text()) == {"passed": False}


def test_default_seeds_and_output_left_to_author(native_stub, monkeypatch):
    root, _ = native_stub
    monkeypatch.setenv("STUB_EXIT", "0")
    assert collector.collect(["gentle_grasp", "clean_bowl"]) == 0
    _, args, _ = json.loads((root / "call.json").read_text())
    assert args == ["gentle_grasp", "clean_bowl", "--device", "cuda:0", "--soup-mode", "stages"]
