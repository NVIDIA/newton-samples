# Revo3 Cat's Cradle

[Back to Newton Samples](../../../README.md#examples) · [Source](example_revo3_cat_cradle.py)

![Single-hand star at the end of the forward motion](images/preview.png)

The Revo3 hand picks up a strand with its little finger, forms a star and
reverses the motion. Its 21 joints follow recorded commands; Newton XPBD
simulates the closed rope, friction and self-contact. Tension control adjusts
spring rest lengths without attaching the rope to the fingers.

## Run

After [setup](../../../README.md#quickstart), run from the repository root:

```sh
uv run --locked -m examples revo3_cat_cradle
```

CUDA is used when available; pass `--device cpu` to override. The first run
downloads and verifies BrainCo's left-hand URDF. For offline proxy rendering,
pass `--urdf /path/to/revo3_left.urdf`.

To record the 18-second motion offscreen (headless Linux requires EGL/OpenGL):

```sh
uv run --locked --with imageio-ffmpeg -m examples revo3_cat_cradle --save-video
```

This writes `revo3-cat-cradle.mp4`; pass a filename after `--save-video` to change it.
Omit `--with imageio-ffmpeg` if FFmpeg with `libx264` is on your `PATH`.

### Optional: render the detailed hand

The default viewer shows collision proxies. To use BrainCo's visual meshes
and texture instead, fetch the pinned assets into a sibling checkout:

```sh
git clone --filter=blob:none --no-checkout https://github.com/BrainCoTech/brainco-description.git ../brainco-description
git -C ../brainco-description sparse-checkout set revo3_system/urdf revo3_system/meshes/hands/visual/left revo3_system/meshes/hands/visual/textures
git -C ../brainco-description checkout --detach 6db7e2ed1d864ee0a3ab6ff62d43a303787137f6
```

Pass the checkout root to `--visual-assets` for interactive viewing, MP4 or USD:

```sh
uv run --locked -m examples revo3_cat_cradle --viewer gl --visual-assets ../brainco-description
uv run --locked -m examples revo3_cat_cradle --viewer usd --visual-assets ../brainco-description --output-path revo3-visual.usda
```

Meshes affect appearance only. Keep the texture available when opening exported USD.

## Validation

```sh
uv run --locked -m examples revo3_cat_cradle --viewer null --test
uv run --locked --dev pytest examples/multiphysics/revo3_cat_cradle/tests
```

`--test` checks all 540 frames: pickup lift (>23 mm), rope stretch (<1.2×),
finger contact, star formation and release. Each frame uses 96 XPBD substeps
with 32 iterations; CUDA batches hand poses and replays captured substeps.

## Attribution

Adapted from Lixin Xu's [Revo3 Newton Cat's Cradle](https://github.com/DavidLXu/Revo3-Newton-CatCradle/tree/b93f0ad2e1c8e78d12ec3fb2acb699bef014bff0).
See [third-party notices](../../../THIRD_PARTY_NOTICES.md) for asset sources and terms.
