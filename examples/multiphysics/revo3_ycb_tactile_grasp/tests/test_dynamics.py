# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import groupby
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.multiphysics.revo3_ycb_tactile_grasp import dynamics


def finger_plan():
    return {
        f: ({"s": 0.54, "s_contact": 0.50, "contact": True} if i < 3 else {"s": 0.40, "contact": False})
        for i, f in enumerate(dynamics.FINGERS)
    }


def test_prescribed_trajectory():
    schedule = list(dynamics.grasp_schedule(finger_plan()))
    groups = [(name, len(list(frames))) for name, frames in groupby(schedule, key=lambda step: step[0])]
    assert groups == [("approach", 24), ("squeeze", 18), ("hold", 18), ("release", 15), ("rest", 6)]
    assert len(schedule) * dynamics.DT == pytest.approx(2.7)
    curls = np.array([[command[f] for f in dynamics.FINGERS] for _, command in schedule])
    pre = np.array([0.49, 0.49, 0.49, 0.34, 0.34])
    closed = np.array([0.54, 0.54, 0.54, 0.40, 0.40])
    # Step one is already moving. Quarter-phase checks distinguish the cosine ramp from a linear interpolation.
    np.testing.assert_allclose(curls[0], pre * (1 - np.cos(np.pi / 24)) / 2)
    np.testing.assert_allclose(curls[5], pre * (1 - np.cos(np.pi / 4)) / 2)
    np.testing.assert_allclose(curls[23], pre)
    np.testing.assert_allclose(curls[32], 0.5 * (closed + pre))
    np.testing.assert_allclose(curls[41:60], np.tile(closed, (19, 1)))
    np.testing.assert_allclose(curls[64], closed + 0.25 * (pre - closed))
    np.testing.assert_allclose(curls[74:], np.tile(pre, (7, 1)))


def test_rejected_frame_is_not_consumed(monkeypatch):
    session = SimpleNamespace(plan={"fingers": finger_plan()}, step_curls=Mock())
    monkeypatch.setattr(dynamics, "_make_session", lambda *_: session)
    grasp = dynamics.Grasp("test", "cpu")
    session.step_curls.side_effect = [RuntimeError("IPC rejection"), {"forces_N": np.zeros(5)}]
    with pytest.raises(RuntimeError, match="IPC rejection"):
        grasp.step()
    assert (grasp.frame, grasp.phase, grasp.force_history) == (0, "ready", [])
    grasp.step()
    assert session.step_curls.call_args_list[0] == session.step_curls.call_args_list[1]
    assert (grasp.frame, grasp.phase) == (1, "approach")
    with pytest.raises(AssertionError, match="Incomplete"):
        grasp.validate()


@pytest.mark.parametrize(
    ("frame", "finger", "value", "error"),
    [
        (12, 4, np.nan, "Invalid per-pad forces"),
        (47, 2, 0, "sustain contact"),
        (47, 2, 0.1, "sustain contact"),
        (47, 3, 2, "Unexpected contact"),
        (80, 0, 2, "did not release"),
    ],
)
def test_validation_catches_invalid_force_histories(monkeypatch, frame, finger, value, error):
    session = SimpleNamespace(plan={"fingers": finger_plan()}, positions=np.zeros((1, 3)))
    monkeypatch.setattr(dynamics, "_make_session", lambda *_: session)
    grasp = dynamics.Grasp("test", "cpu")
    for phase, _ in grasp.schedule:
        # Only the three fingers prescribed to touch must establish load.
        force = np.array([3.0, 2.0, 1.0, 0.0, 0.0]) if phase == "hold" else np.zeros(5)
        session.step_curls = Mock(return_value={"forces_N": force})
        grasp.step()
    grasp.validate()
    assert (grasp.frame, grasp.phase) == (81, "rest")
    grasp.step()
    session.step_curls.assert_called_once()
    grasp.force_history[frame][finger] = value
    with pytest.raises(AssertionError, match=error):
        grasp.validate()


@pytest.mark.cuda
@pytest.mark.parametrize("object_id,contacts", [("013_apple", 5), ("006_mustard_bottle", 3)])
def test_complete_grasp(cuda_device, object_id, contacts):
    from examples.multiphysics.revo3_ycb_tactile_grasp.assets import prepare_source

    prepare_source()
    grasp = dynamics.Grasp(object_id, "cuda:0")
    session = grasp.session
    assert tuple(session.hand.fingers) == dynamics.FINGERS
    assert sum(r.stop - r.start for r in session.ranges.values()) == 7756
    assert session.hand.model.tet_count == 26546
    rigid = session.hand.rigid_ranges[0]
    initial_object = session.positions[rigid].copy()
    assert sum(f["contact"] for f in session.plan["fingers"].values()) == contacts
    for _ in range(dynamics.NUM_FRAMES):
        grasp.step()
        assert session.last["converged"]
        assert session.last["max_residual_N"] <= 1.0e-6
        assert session.last["min_tet_jacobian"] >= 0.05
        np.testing.assert_allclose(session.positions[rigid], initial_object, atol=1e-12, rtol=0)
        if grasp.frame == 44:  # Check the lightweight readout against upstream at a loaded frame.
            snapshot = session.hand.snapshot(optical=False)
            reference = [snapshot["fingers"][f]["force_world_N"] for f in dynamics.FINGERS]
            np.testing.assert_allclose(session.last["force_vectors_N"], reference, rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(
                session.last["object_force_N"], snapshot["rigid_meshes"][0]["force_world_N"], rtol=1e-6, atol=1e-8
            )
    grasp.validate()
