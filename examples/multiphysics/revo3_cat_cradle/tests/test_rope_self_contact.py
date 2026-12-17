# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import newton
import numpy as np
import pytest
import warp as wp

from ..rope_solver import RopeSolverXPBD, _ShortRopeGrid, configure_rope_grid, rope_self_contacts


def _delta(grid, x, v, w, radii, mu, cohesion, dt, relaxation, seed):
    device = grid.device
    q = wp.array(x, dtype=wp.vec3, device=device)
    grid.build(q, 2 * float(radii.max()) + cohesion)
    delta = wp.array(seed, dtype=wp.vec3, device=device)
    wp.launch(
        rope_self_contacts,
        dim=len(x),
        inputs=[
            grid.id,
            q,
            wp.array(v, dtype=wp.vec3, device=device),
            wp.array(w, dtype=float, device=device),
            wp.array(radii, dtype=float, device=device),
            wp.ones(len(x), dtype=int, device=device),
            mu,
            cohesion,
            float(radii.max()),
            dt,
            relaxation,
        ],
        outputs=[delta],
        device=device,
    )
    return delta.numpy()


def _all_pairs(x, v, w, radii, mu, cohesion, dt, relaxation, seed):
    # Independent float64 reference; no broadphase or Warp contact code.
    x, v, w, radii = (a.astype(np.float64) for a in (x, v, w, radii))
    gap = np.abs(np.arange(len(x))[:, None] - np.arange(len(x))[None, :])
    offset = x[:, None] - x[None, :]
    distance = np.linalg.norm(offset, axis=-1)
    error = distance - radii[:, None] - radii[None, :]
    denom = w[:, None] + w[None, :]
    valid = (np.minimum(gap, len(x) - gap) > 2) & (distance > 0) & (error <= cohesion) & (denom > 0)
    i, j = np.nonzero(valid)
    n = offset[i, j] / distance[i, j, None]
    rel = v[i] - v[j]
    tangent = rel - n * (rel * n).sum(axis=-1, keepdims=True)
    speed = np.linalg.norm(tangent, axis=-1, keepdims=True)
    tangent /= np.where(speed > 0, speed, 1)
    friction = np.maximum(mu * error[i, j, None], -speed * dt)
    result = seed.astype(np.float64)
    np.add.at(result, i, (tangent * friction - n * error[i, j, None]) * (w[i] * relaxation / denom[i, j])[:, None])
    return result


@pytest.mark.cuda
@pytest.mark.parametrize(("n", "width"), [(6, 0.001), (33, 0.03), (180, 0.0015), (256, 0.01), (257, 0.004)])
def test_cloud_deltas(cuda_device, n, width):
    rng = np.random.default_rng(1204)
    x = rng.normal(0, width, (n, 3)).astype(np.float32)
    x[3] = x[0]  # Exact coincidence has no defined normal or impulse.
    v = rng.normal(0, 0.3, (n, 3)).astype(np.float32)
    w = rng.uniform(0.1, 3, n).astype(np.float32)
    w[::5] = 0
    radii = rng.uniform(0.0007, 0.0013, n).astype(np.float32)
    # XPBD has already written particle/hand contact deltas. Add, don't replace.
    seed = rng.normal(0, 0.001, x.shape).astype(np.float32)
    args = (x, v, w, radii, 0.35, 0.0002, 1 / 2880, 0.65, seed)
    reference = _all_pairs(*args)
    model = _model(n, "cuda:0")
    stock = model.particle_grid
    RopeSolverXPBD(model)
    for grid in (stock, model.particle_grid):
        np.testing.assert_allclose(_delta(grid, *args), reference, rtol=2e-5, atol=2e-8)


@pytest.mark.cuda
@pytest.mark.parametrize(("mu", "speed", "slide"), [(0.0, 3.0, 0.0), (0.5, 3.0, 0.00025), (0.5, 0.01, 0.0001)])
def test_loop_seam_and_friction(cuda_device, mu, speed, slide):
    n = 12
    x = np.zeros((n, 3), np.float32)
    x[:, 0] = np.arange(n) * 0.01
    # Neighbors on either side of the seam all overlap particle zero but
    # cannot collide with it. Nor can its exactly coincident non-neighbor.
    x[[1, 2, -2, -1], 0] = -0.001
    x[7] = x[0]
    x[5, 0] = 0.0015
    # All particles project to one Y-Z bin; depth must still reject the rest.
    v = np.zeros_like(x)
    v[0, 1] = speed
    args = (x, v, np.ones(n, np.float32), np.full(n, 0.001, np.float32), mu, 0.0, 0.01, 1.0, np.zeros_like(x))
    delta = _delta(_ShortRopeGrid("cuda:0"), *args)
    np.testing.assert_allclose(delta[0], [-0.00025, -slide / 2, 0.0], rtol=1e-6, atol=1e-9)


@wp.kernel
def _mark_candidates(grid: wp.uint64, x: wp.array[wp.vec3], radius: float, marked: wp.array2d[int]):
    i = wp.tid()
    for j in wp.hash_grid_query(grid, x[i], radius):
        marked[i, j] = 1


@pytest.mark.cuda
@pytest.mark.parametrize("axis", range(3))
def test_grid_covers_stock_buckets_after_motion(cuda_device, axis):
    # Include signed cell boundaries and periodic aliases. Query at positions
    # different from the build, just as XPBD does after the first iteration.
    width = 1 / 512
    points = np.zeros((78, 3), np.float32)
    plane = np.arange(-6, 7) * width
    points[:, 0] = np.tile(plane, 6) + np.repeat([-128, 0, 128], 26) * width
    points[:, 1] = np.repeat([-0.25, 0.25] * 3, 13) * width
    q = wp.array(np.roll(points, axis, axis=1), dtype=wp.vec3)
    moved = points + np.array([1.25, 0.25, -0.25]) * width
    query = wp.array(np.roll(moved, axis, axis=1), dtype=wp.vec3)
    coverage = []
    for grid in (wp.HashGrid(128, 128, 128), _ShortRopeGrid("cuda:0")):
        grid.build(q, radius=width)
        marked = wp.zeros((len(points), len(points)), dtype=int)
        wp.launch(_mark_candidates, len(points), inputs=[grid.id, query, width, marked])
        coverage.append(marked.numpy().astype(bool))
    stock, coarse = coverage
    assert stock.any() and (coarse & ~stock).any()
    assert not (stock & ~coarse).any()


def _model(n, device):
    b = newton.ModelBuilder()
    for i in range(n):
        b.add_particle((float(i), 0.0, 0.0), (0.0, 0.0, 0.0), mass=1.0, radius=0.001)
    return b.finalize(device=device)


def test_cpu_retains_stock_grid():
    n = 16
    model = _model(n, "cpu")
    original = model.particle_grid
    configure_rope_grid(model)
    RopeSolverXPBD(model)
    assert model.particle_grid is original
    rng = np.random.default_rng(933)
    x = rng.normal(0, 0.001, (n, 3)).astype(np.float32)
    args = (x, x * 100, np.ones(n, np.float32), np.full(n, 0.001, np.float32), 0.25, 0, 0.001, 0.35, np.zeros_like(x))
    np.testing.assert_allclose(_delta(original, *args), _all_pairs(*args), rtol=2e-5, atol=2e-8)


@pytest.mark.cuda
@pytest.mark.parametrize(("n", "short"), [(1, False), (6, True), (256, True), (257, False)])
def test_cuda_grid_selection(cuda_device, n, short):
    model = _model(n, "cuda:0")
    original = model.particle_grid
    configure_rope_grid(model)
    RopeSolverXPBD(model)
    if short:
        assert isinstance(model.particle_grid, _ShortRopeGrid)
    else:
        assert model.particle_grid is original
    # A second solver on the same model must not invalidate captured grid handles.
    existing = model.particle_grid
    configure_rope_grid(model)
    RopeSolverXPBD(model)
    assert model.particle_grid is existing
