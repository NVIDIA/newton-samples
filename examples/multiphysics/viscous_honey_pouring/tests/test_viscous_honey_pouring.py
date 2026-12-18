# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing

import newton.viewer
import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from examples.multiphysics.viscous_honey_pouring import example_viscous_honey_pouring as honey
from examples.multiphysics.viscous_honey_pouring.franka_arm import GRIP, HAND_IN_SCOOP, PAD_CENTER


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "abc"])
def test_invalid_viscosity(value, capsys):
    parser = honey.Example.create_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([f"--viscosity={value}"])
    assert exc.value.code == 2
    assert "--viscosity: viscosity must be finite and positive" in capsys.readouterr().err


def test_deposition_partition():
    x, z = honey.PLATE_X, honey.PLATE_TOP
    positions = np.array([[x, 0, z], [x, 0, z + 0.06], [x + 0.1, 0, z], [x, 0, z - 0.01]])
    assert honey.deposition_counts(positions) == (1, 2, 1)


def test_hand_tracks_handle_through_pour():
    # Video frames and world-space elbow, wrist and hand positions (metres).
    tilted = ([0.2792, 0.0008, 0.4810], [0.7195, 0.0040, 0.2112], [0.6171, 0.0040, 0.1802])
    landmarks = {
        0: ([0.0680, 0, 0.6416], [0.3595, 0, 0.2857], [0.3993, 0, 0.1864]),
        108: ([0.1885, -0.0001, 0.5866], [0.6538, 0.0005, 0.2794], [0.5702, 0.0005, 0.2126]),
        192: tilted,
        240: tilted,
        288: ([0.0519, 0.0008, 0.6447], [0.5097, 0.0142, 0.3432], [0.4782, 0.0142, 0.2410]),
        336: ([-0.0209, -0.0028, 0.6483], [0.3594, 0.1079, 0.3526], [0.3832, 0.1080, 0.2482]),
        479: ([-0.0267, -0.0041, 0.6478], [0.3554, 0.1210, 0.3577], [0.3792, 0.1210, 0.2533]),
    }
    with wp.ScopedDevice("cpu"), closing(newton.viewer.ViewerNull()) as viewer:
        sample = honey.Example(viewer, honey.Example.create_parser().parse_args([]))
        ids = [sample.model.body_label.index(f"fr3/fr3_{link}") for link in ("link0", "link3", "link7", "hand")]
        for frame, expected in landmarks.items():
            sample.frame = frame
            sample.render()
            poses = sample.state.body_q.numpy()
            np.testing.assert_allclose(poses[ids, :3], [[0, 0, 0], *expected], atol=0.001)
            hand, cup = poses[sample.arm.hand], poses[sample.cup]
            hand_rot, cup_rot = Rotation.from_quat(hand[3:]), Rotation.from_quat(cup[3:])
            np.testing.assert_allclose(hand[:3] + hand_rot.apply(PAD_CENTER), cup[:3] + cup_rot.apply(GRIP), atol=0.001)
            assert (hand_rot.inv() * cup_rot * HAND_IN_SCOOP).magnitude() < np.deg2rad(1)


def test_reservoir_and_stream_visibility(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    output = str(tmp_path / "pour.usdc")
    with wp.ScopedDevice("cpu"), closing(newton.viewer.ViewerUSD(output, num_frames=193)) as viewer:
        sample = honey.Example(viewer, honey.Example.create_parser().parse_args([]))
        expected = []
        for _ in range(193):
            sample.step()
            sample.render()
            expected.append(sample.emitted)
    stage = Usd.Stage.Open(output)
    fill = UsdGeom.Mesh.Get(stage, "/root/spoon_fill")
    stream = UsdGeom.PointInstancer.Get(stage, "/root/honey")
    positions = stream.GetPositionsAttr()
    assert fill.ComputeVisibility(0) == "inherited" and len(fill.GetPointsAttr().Get(0)) > 0
    assert stream.ComputeVisibility(0) == "invisible" and len(positions.Get(0)) == 0
    for t, emitted in zip(positions.GetTimeSamples(), expected, strict=True):
        assert len(positions.Get(t)) == emitted
        assert (fill.ComputeVisibility(t) != "invisible") == (emitted < sample.capacity)
    assert 0 < expected[150] < expected[-1] == sample.capacity

    # The pool itself gets smaller, independently of cup translation and rotation.
    def span(t):
        vertices = np.asarray(fill.GetPointsAttr().Get(t))
        return np.linalg.norm(vertices[0] - vertices[20])

    assert span(positions.GetTimeSamples()[150]) < span(0)


def check_metered_pour():
    with closing(newton.viewer.ViewerNull(num_frames=241)) as viewer:
        sample = honey.Example(viewer, honey.Example.create_parser().parse_args([]))
        for _ in range(108):
            sample.step()
        assert sample.emitted == 0
        assert sample.graph is None
        sample.step()
        assert 0 < sample.emitted < sample.capacity
        device = sample.model.device
        expect_graph = device.is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported()
        graph = sample.graph
        assert (graph is not None) == expect_graph
        for _ in range(132):
            sample.step()
        assert sample.graph is graph  # New particle layers must not require recapture.
        sample.test_final()
        deposited, spilled, above_band = sample.counts()
        assert deposited + spilled + above_band == sample.capacity
        assert deposited > sample.capacity // 2
        assert spilled == 0
        assert above_band > sample.capacity // 5


def test_cpu_pour():
    with wp.ScopedDevice("cpu"):
        check_metered_pour()


@pytest.mark.cuda
def test_cuda_pour(cuda_device):
    check_metered_pour()


@pytest.mark.cuda
def test_cuda_low_viscosity_grid_rebuild(cuda_device):
    with closing(newton.viewer.ViewerNull(num_frames=honey.FRAMES)) as viewer:
        args = honey.Example.create_parser().parse_args(["--viscosity", "0.001"])
        sample = honey.Example(viewer, args)
        for _ in range(honey.FRAMES):
            sample.step()

        if wp.is_mempool_enabled(sample.model.device) and wp.is_conditional_graph_supported():
            assert sample.graph is not None
        # counts() also checks the accumulated sparse-grid rebuild status after replay.
        deposited, spilled, above_band = sample.counts()
        assert sample.emitted == sample.capacity == deposited + spilled + above_band
        assert deposited > 0
        # Thin liquid may spill onto the ground, but not fall through it.
        assert sample.state.particle_q.numpy()[: sample.emitted, 2].min() >= -honey.SPACING
