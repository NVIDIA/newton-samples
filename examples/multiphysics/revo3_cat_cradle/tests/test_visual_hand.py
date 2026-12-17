# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import xml.etree.ElementTree as ET
from pathlib import Path

import newton.viewer
import numpy as np
import pytest
import warp as wp
from PIL import Image

from ..example_revo3_cat_cradle import Example
from ..hand import default_urdf
from ..visual_hand import LEFT_URDF, VisualHand


@pytest.fixture
def local_visual_assets(tmp_path):
    # Reuse the small kinematic description required by the default sample.
    # All visual geometry and the texture in this fixture are generated locally.
    urdf = tmp_path / LEFT_URDF
    urdf.parent.mkdir(parents=True)
    tree = ET.parse(default_urdf())
    for link in tree.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    material = ET.SubElement(tree.getroot(), "material", name="test_pad")
    ET.SubElement(material, "color", rgba="0.2 0.3 0.4 1")
    ET.SubElement(material, "texture", filename="pad.png")
    link = tree.find("./link[@name='left_little_DIP_link']")
    for offset in ("0 0 0", "0.001 0 0"):
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz=offset)
        ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename="pad.obj", scale="1 2 1")
        ET.SubElement(visual, "material", name="test_pad")
    tree.write(urdf)
    (urdf.parent / "pad.obj").write_text("v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n")
    Image.new("RGB", (2, 2), (190, 90, 30)).save(urdf.parent / "pad.png")
    return tmp_path


def test_missing_visual_checkout(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        Example.create_parser().parse_args(["--visual-assets", str(tmp_path)])
    assert error.value.code == 2
    assert "expected a brainco-description checkout" in capsys.readouterr().err


def test_local_visual_hand(local_visual_assets, monkeypatch):
    def no_download():
        pytest.fail("A local URDF or visual checkout must not trigger a download")

    monkeypatch.setattr("examples.multiphysics.revo3_cat_cradle.example_revo3_cat_cradle.default_urdf", no_download)
    parser = Example.create_parser()
    with wp.ScopedDevice("cpu"):
        viewer, proxy_viewer = newton.viewer.ViewerNull(), newton.viewer.ViewerNull()
        try:
            ex = Example(viewer, parser.parse_args(["--visual-assets", str(local_visual_assets)]))
            proxy = Example(proxy_viewer, parser.parse_args(["--urdf", str(local_visual_assets / LEFT_URDF)]))
            assert proxy.visual_hand is None
            hand = ex.visual_hand
            assert hand.links == ["left_little_DIP_link"]
            assert hand.model.shape_count == 3  # Two meshes on one link, plus the ground.
            np.testing.assert_allclose(hand.model.shape_transform.numpy()[1, :3], [0.001, 0, 0])
            np.testing.assert_allclose(hand.model.shape_scale.numpy()[1], [1, 2, 1])
            np.testing.assert_allclose(hand.model.shape_color.numpy()[0], [0.2, 0.3, 0.4])
            assert hand.model.shape_flags.numpy()[0] == int(newton.ShapeFlags.VISIBLE)
            assert hand.model.shape_source[0].uvs.shape == (3, 2)
            assert hand.model.shape_source[0].texture == str((local_visual_assets / LEFT_URDF).with_name("pad.png"))

            ex.step()
            ex.render()
            proxy.step()
            np.testing.assert_array_equal(ex.sim.model.shape_flags.numpy(), proxy.sim.model.shape_flags.numpy())
            np.testing.assert_allclose(ex.sim.state.particle_q.numpy(), proxy.sim.state.particle_q.numpy(), atol=1e-6)
            expected = ex.sim.as_warp(ex.sim.transforms[hand.links[0]])
            np.testing.assert_allclose(hand.state.body_q.numpy()[0], list(expected), atol=1e-6)
        finally:
            viewer.close()
            proxy_viewer.close()


def test_visual_usd_animation(local_visual_assets, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom

    output = tmp_path / "hand.usda"
    with wp.ScopedDevice("cpu"):
        viewer = newton.viewer.ViewerUSD(str(output), num_frames=2)
        try:
            ex = Example(viewer, Example.create_parser().parse_args(["--visual-assets", str(local_visual_assets)]))
            positions = []
            # Sample two different FK poses without running several seconds of physics.
            for frame, time in enumerate((0, 3.5)):
                ex.frame = frame
                ex.sim.transforms = ex.sim.hand.fk(ex.forward.sample(time)[0])
                positions.append(ex.sim.transforms["left_little_DIP_link"][:3, 3])
                ex.render()
        finally:
            viewer.close()
    stage = Usd.Stage.Open(str(output))
    assert UsdGeom.Mesh.Get(stage, "/root/rope")
    attr = stage.GetPrimAtPath("/root/model/shapes/shape_0/instance_0").GetAttribute("xformOp:translate")
    assert not np.allclose(*positions)
    np.testing.assert_allclose([attr.Get(t) for t in attr.GetTimeSamples()], positions, atol=1e-6)
    assert any(
        a.GetTypeName() == Sdf.ValueTypeNames.Asset and a.Get() and Path(a.Get().resolvedPath).name == "pad.png"
        for p in stage.Traverse()
        for a in p.GetAttributes()
    )


@pytest.mark.parametrize("missing", ["pad.obj", "pad.png"])
def test_missing_visual_asset(local_visual_assets, missing):
    urdf = local_visual_assets / LEFT_URDF
    urdf.with_name(missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        VisualHand(urdf, "cpu")
