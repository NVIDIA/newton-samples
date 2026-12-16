# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess

import pytest

from examples.multiphysics.tabechef_kitchen import assets
from examples.multiphysics.tabechef_kitchen.example_tabechef_kitchen import Example


def test_default_needs_no_checkout_and_invalid_override_fails_early(tmp_path, monkeypatch):
    monkeypatch.delenv("TABECHEF_SOURCE", raising=False)
    monkeypatch.setenv("NEWTON_CACHE_PATH", str(tmp_path / "no-assets"))
    parser = Example.create_parser()
    default = parser.parse_args([])
    assert default.original_assets is None and not default.handoff_only
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--original-assets", str(tmp_path)])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="Provide a pinned"):
        assets.prepare_source()
    assert not (tmp_path / "no-assets").exists()


def test_local_checkout_and_legacy_cache(tmp_path, monkeypatch):
    upstream = tmp_path / "author"
    upstream.mkdir()
    git = ["git", "-C", str(upstream)]
    subprocess.run([*git, "init", "-q"], check=True)
    lid = "runtime/assets/objects/skill_task/hinged_box/object.usd"
    verifier = "runtime/scripts/verify_episode.py"
    for name in (lid, verifier):
        path = upstream / name
        path.parent.mkdir(parents=True)
        path.touch()
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixtures"], check=True
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setenv("NEWTON_CACHE_PATH", str(tmp_path / "cache"))
    monkeypatch.delenv("TABECHEF_SOURCE", raising=False)
    monkeypatch.setattr(assets, "REVISION", revision)
    assert assets.prepare_source(upstream) == upstream
    monkeypatch.setenv("TABECHEF_SOURCE", str(upstream))
    assert assets.prepare_source() == upstream
    assert Example.create_parser().parse_args(["--original-assets", str(upstream)]).original_assets == upstream
    monkeypatch.delenv("TABECHEF_SOURCE")
    cached = tmp_path / "cache" / "tabechef" / revision
    cached.parent.mkdir(parents=True)
    upstream.rename(cached)
    assert assets.prepare_source() == assets.prepare_source(handoff_only=True) == cached
    monkeypatch.setattr(assets, "REVISION", "0" * 40)
    with pytest.raises(ValueError, match="revision"):
        assets.prepare_source(cached)
