# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import warp as wp

from ..tension import DeviceTension, adjust_lengths


def _loop(n, budget):
    rng = np.random.default_rng(2026)
    angles = np.cumsum(rng.uniform(0.5, 1.5, n))
    angles *= 2.0 * np.pi / angles[-1]
    points = 0.08 * np.column_stack([np.cos(angles), np.sin(angles), np.sin(2.0 * angles) * 0.2])
    initial = rng.uniform(0.5, 1.5, n).astype(np.float32)
    initial *= budget / initial.sum()
    bend = rng.uniform(0.001, 0.03, n).astype(np.float32)
    return points.astype(np.float32), initial, bend


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize(("n", "budget"), [(7, 0.05), (180, 0.44), (257, 1.1), (1027, 0.44)])
def test_device_tension_matches_reference(device, n, budget):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    points, initial, bend = _loop(n, budget)
    rest = initial.copy()
    controller = DeviceTension(initial, device)
    spring_rest = wp.array(np.concatenate([rest, bend]), device=device)
    q = wp.array(points, dtype=wp.vec3, device=device)
    for stretch, dt, take_up, force in [(1.0, 0.001, 0.01, 0.08), (0.3, 0.1, 0.04, 0.0), (3.0, 0.02, 0.0, 1.0)]:
        q.assign(points * stretch)
        controller.update(q, spring_rest, 800.0, dt, take_up, force)
        rest = adjust_lengths(points * stretch, rest, initial, 800.0, dt, take_up, force)
        actual = spring_rest.numpy()
        np.testing.assert_allclose(actual[:n], rest, atol=1e-8, rtol=3e-6)
        np.testing.assert_array_equal(actual[n:], bend)


@pytest.mark.cuda
def test_device_tension_graph_replay():
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    points, initial, bend = _loop(180, 0.44)
    q = wp.array(points, dtype=wp.vec3, device=device)
    spring_rest = wp.array(np.concatenate([initial, bend]), device=device)
    controller = DeviceTension(initial, device)
    with wp.ScopedCapture(device=device) as capture:
        controller.update(q, spring_rest, 800.0, 0.005, 0.02, 0.10)

    rest = initial.copy()
    for stretch in [1.2, 0.25, 1.8, 0.6]:
        q.assign(points * stretch)
        wp.capture_launch(capture.graph)
        rest = adjust_lengths(points * stretch, rest, initial, 800.0, 0.005, 0.02, 0.10)
        actual = spring_rest.numpy()
        np.testing.assert_allclose(actual[: len(rest)], rest, atol=1e-8, rtol=3e-6)
        np.testing.assert_array_equal(actual[len(rest) :], bend)
