# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive the upstream Revo3 FEM/IPC session with its prescribed 30 Hz grasp."""

import math
from contextlib import ExitStack, contextmanager
from functools import partial
from threading import RLock
from time import perf_counter

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "little")
DT = 1.0 / 30.0
PHASES = (("approach", 24), ("squeeze", 18), ("hold", 18), ("release", 15), ("rest", 6))
NUM_FRAMES = sum(count for _, count in PHASES)
_ADAPTER_LOCK = RLock()


def grasp_schedule(finger_plan):
    """Yield (phase, curls) for each *end* of a physics step; no GPU or assets needed."""
    closed = {f: finger_plan[f]["s"] for f in FINGERS}
    preshape = {}
    for f in FINGERS:
        record = finger_plan[f]
        if record["contact"]:
            touch = record["s_contact"]
            preshape[f] = touch - 0.25 * (closed[f] - touch)
        else:
            # E.g. the mustard bottle: these fingers stop before their links hit the object.
            preshape[f] = 0.85 * closed[f]

    start = dict.fromkeys(FINGERS, 0.0)
    for (phase, count), target in zip(PHASES, (preshape, closed, closed, preshape, preshape), strict=True):
        for step in range(1, count + 1):
            blend = 0.5 - 0.5 * math.cos(math.pi * (step / count))
            yield phase, {f: start[f] + blend * (target[f] - start[f]) for f in FINGERS}
        start = target


@contextmanager
def _temporary_binding(module, name, value):
    previous = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, previous)


def _warp_120_cg():
    """Keep upstream's nested CG loop; supply Warp 1.20's additional norm-report buffer."""
    from vbd_tactile import ipc_gpu_nested_cg
    from warp._src.optim.linear import _initialize_absolute_tolerance

    class NestedCG(ipc_gpu_nested_cg.NestedCG):
        def _run(self, A, b, x, M):
            initialize = partial(_initialize_absolute_tolerance, rhs_norm_sq=self.rhs_norm_sq)
            # Only called while recording a graph. Bind the checkout's import for
            # this call; do not replace the function in the installed Warp module.
            with _ADAPTER_LOCK, _temporary_binding(ipc_gpu_nested_cg, "_initialize_absolute_tolerance", initialize):
                return super()._run(A, b, x, M)

    return NestedCG


def _make_session(object_id, device):
    # prepare_source() must have installed the pinned checkout on sys.path.
    import newton
    import warp as wp
    from revo3_grasp.sim import GraspSession
    from vbd_tactile import ipc_gpu_contact_hessian, ipc_gpu_hessian, ipc_gpu_kernels, ipc_vbd
    from vbd_tactile.revo3 import contact_resultants

    class TactileSession(GraspSession):
        @property
        def positions(self):
            return self.hand.state.particle_q.numpy()

        def step_curls(self, curls):
            # The solver checks acceptance before returning; reading the resultant
            # below waits on this device. No global GPU barriers are needed for timing.
            start = perf_counter()
            diag = self._step(curls)
            self.curls = dict(curls)
            self._update_snapshot(diag=diag)
            self.last["wall_ms"] = (perf_counter() - start) * 1000
            return self.last

        def _update_snapshot(self, wall_ms=0.0, diag=None):
            # Use the pinned solver's own force reduction. Its general-purpose
            # snapshot also downloads every FEM node and computes unused local meshes.
            hand = self.hand
            solver = hand.solver
            totals = hand._contact_resultants
            totals.zero_()
            wp.launch(
                contact_resultants,
                hand.model.particle_count,
                inputs=[solver._particle_owners, solver.contact_forces, solver.self_contact_forces],
                outputs=[totals],
                device=hand.model.device,
            )
            net = totals.numpy().sum(axis=0)
            vectors = net[: len(FINGERS)]
            self.last = {
                "status": "ok",
                "wall_ms": wall_ms,
                "forces_N": np.linalg.norm(vectors, axis=1),
                "force_vectors_N": vectors,
                "object_force_N": net[len(FINGERS)],
            }
            if diag is not None:
                self.last.update(
                    (k, getattr(diag, k))
                    for k in ("converged", "iterations", "internal_substeps", "max_residual_N", "min_tet_jacobian")
                )

    pair = (newton.__version__, wp.__version__)
    # Upstream checks an explicit allowlist. Locked Newton 1.9 and current main
    # both use the same Warp 1.20 CG interface. Keep its nested CUDA graph intact.
    warp_120 = pair in {("1.9.0", "1.20.1"), ("1.10.0.dev0", "1.20.1")}
    with _ADAPTER_LOCK, ExitStack() as stack, wp.ScopedDevice(device):
        if warp_120:
            stack.enter_context(
                _temporary_binding(ipc_vbd, "SUPPORTED_RUNTIME_PAIRS", ipc_vbd.SUPPORTED_RUNTIME_PAIRS | {pair})
            )
            from vbd_tactile import ipc_gpu_graph

            stack.enter_context(_temporary_binding(ipc_gpu_graph, "NestedCG", _warp_120_cg()))
        # Full unrolling of the 9x9/12x12 Hessian loops takes minutes per
        # translation unit. Keep them as loops without changing the equations.
        for module in (ipc_gpu_kernels, ipc_gpu_hessian, ipc_gpu_contact_hessian):
            if wp.get_module_options(module).get("max_unroll") != 4:
                wp.set_module_options({"max_unroll": 4}, module=module)
        return TactileSession(object_id, device=device, dt=DT)


class Grasp:
    """One complete prescribed grasp. The raw session exposes live gel positions and force vectors."""

    def __init__(self, object_id, device):
        self.session = _make_session(object_id, device)
        self.schedule = tuple(grasp_schedule(self.session.plan["fingers"]))
        self.frame = 0  # The upstream thumb-opposition setup step is not an animation frame.
        self.phase = "ready"
        self.force_history = []

    def step(self):
        """Advance one accepted frame, leaving the final rest pose displayed when finished."""
        if self.frame == NUM_FRAMES:
            return
        phase, curls = self.schedule[self.frame]
        result = self.session.step_curls(curls)
        self.force_history.append(np.array(result["forces_N"], copy=True))
        self.phase = phase
        self.frame += 1

    def validate(self):
        """Require all intended pads to sustain load during hold and unload at rest."""
        if self.frame != NUM_FRAMES:
            raise AssertionError(f"Incomplete grasp: {self.frame}/{NUM_FRAMES} frames")
        forces = np.asarray(self.force_history)
        if forces.shape != (NUM_FRAMES, len(FINGERS)) or not np.isfinite(forces).all() or np.any(forces < 0):
            raise AssertionError("Invalid per-pad forces in grasp history")
        if not np.isfinite(self.session.positions).all():
            raise AssertionError("Non-finite final FEM positions")
        hold = forces[[phase == "hold" for phase, _ in self.schedule]].min(axis=0)
        rest = forces[-1]
        for j, finger in enumerate(FINGERS):
            if not self.session.plan["fingers"][finger]["contact"]:
                if forces[:, j].max() >= 0.05:
                    raise AssertionError(f"Unexpected contact on {finger}: {forces[:, j].max():.3g} N")
                continue
            # Even the softest planned hold (the mug's little finger) exceeds 1 N.
            if hold[j] < 0.5:
                raise AssertionError(f"{finger} did not sustain contact: {hold[j]:.3g} N")
            if rest[j] > 0.25 * hold[j]:
                raise AssertionError(f"{finger} did not release: {hold[j]:.3g} N held, {rest[j]:.3g} N at rest")
