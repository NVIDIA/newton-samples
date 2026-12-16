# Revo3 YCB Tactile Grasp

[Back to Newton Samples](../../../README.md#examples) · [Source](example_revo3_ycb_tactile_grasp.py)

![A right hand with rounded gray fingers, a dark palm and orange fingertip markers holds a textured YCB apple.](images/preview.png)

The Revo3 right hand squeezes a **fixed** YCB object, holds, then releases.
The finger motion is prescribed. A Warp FEM/IPC solver uses Newton states to
simulate deformation, friction and contact forces in five fingertip gels
(7,756 nodes, 26,546 tetrahedra). The object is not lifted.

The preview shows frame 44 in `--proxy-hand` mode: gray capsules follow the
joints and orange spheres mark the simulated pad centers. The apple is a
[YCB scan (Calli et al., CC BY 4.0)](../../../THIRD_PARTY_NOTICES.md#revo3-ycb-tactile-grasp).

## Run

After [setup](../../../README.md#quickstart), run from the repository root on an NVIDIA CUDA GPU:

```sh
uv run --locked -m examples revo3_ycb_tactile_grasp
```

The default is GPU 0, the apple, and the detailed hand. Add `--proxy-hand` for
the preview geometry or `--device cuda:1` to select another GPU. Use `--object`
to choose `013_apple`, `017_orange`, `011_banana`, `005_tomato_soup_can`,
`025_mug`, or `006_mustard_bottle`. The two views use identical physics.

On first use Python downloads and verifies a [pinned upstream archive](https://github.com/DavidLXu/revo3-ycb-tactile-grasp/tree/cf555642878f3e4b0c7864fde86a3fd547f01c84).
It caches the matching hand, gel volumes, scans, collision meshes, plans and
solver for offline reuse. No manual clone or Git installation is needed for
this download. Set `NEWTON_CACHE_PATH` to choose the cache directory. To use
an existing checkout of the same revision, pass `--original-assets PATH` or set
`REVO3_GRASP_SOURCE`. Proxy mode still needs the external hand and solver; the
sample's Apache-2.0 license does not cover them.

To record the GL view on a headless GPU machine (Linux requires EGL/OpenGL):

```sh
uv run --locked --with imageio-ffmpeg -m examples revo3_ycb_tactile_grasp --mp4 revo3-apple.mp4
```

The default recording is 81 frames at 30 fps (2.7 s). Add `--proxy-hand` for
the README view or `--object 025_mug` for a different grasp. If FFmpeg with
`libx264` is on `PATH`, omit `--with imageio-ffmpeg`.

## Validation

```sh
uv run --locked -m examples revo3_ycb_tactile_grasp --viewer null --test
uv run --locked pytest examples/multiphysics/revo3_ycb_tactile_grasp/tests --require-cuda --sample-time-budget 180
```

`--test` runs all 81 steps at 30 Hz, checks that each planned pad sustains at
least 0.5 N throughout hold and unloads to at most a quarter of that load at
rest, and prints the five peak forces. Unplanned contacts must stay below 0.05 N. All five
pads grip the apple; only the thumb, index and middle fingers grip the mustard bottle.
The solver replays its internal CUDA graph and checks each step for convergence.

## Credits

Based on [Lixin Xu and Ke Zhang's original demonstration](https://github.com/DavidLXu/revo3-ycb-tactile-grasp).
See the [third-party notices](../../../THIRD_PARTY_NOTICES.md#revo3-ycb-tactile-grasp) for asset sources and terms.
