# Viscous Honey Pouring

[Back to Newton Samples](../../../README.md#examples) · [Source](example_viscous_honey_pouring.py)

![A Franka robot holds a blue scoop and pours honey onto a plate.](images/preview.png)

A Franka FR3 tilts a scoop over a plate, holds, then withdraws as in the
[published 20-second shot](https://github.com/real2worlds2real/scene_demos/blob/bf4903a40dbddf76593eae1391368cb42152596d/videos/04-honey-pour.mp4).
The scoop follows the robot's seven joints; the grip is prescribed.
Newton's implicit MPM solver simulates the discharged particles and their contact
with the plate. The shrinking pool inside the scoop shows the remaining inventory.

## Run

After [setup](../../../README.md#quickstart), run from the repository root:

```sh
uv run --locked -m examples viscous_honey_pouring --viewer gl
```

The first run downloads the [Franka model](../../../THIRD_PARTY_NOTICES.md#runtime-downloaded-franka-robot-asset)
through Newton's asset helper and needs internet access and Git on `PATH`.
Subsequent runs use the cache. No Blender installation or scene checkout is required.

## Validation

`--viscosity` sets the dynamic viscosity in Pa·s (default: 12). Physics advances
in fixed 1/120 s steps; emission at source times 2.0–4.82 s appears at 4.5–8.0 s in the video.

```sh
uv run --locked -m examples viscous_honey_pouring --viewer null --test
uv run --locked -m examples viscous_honey_pouring --device cuda:0 --viewer null --viscosity 0.001 --test
uv run --locked --dev pytest examples/multiphysics/viscous_honey_pouring/tests
```

`--test` prints the counts of deposited, spilled and above-band particles.
The measurement band extends 5 mm above the plate: particles high in the pile
can be above-band without having spilled. At low viscosity the liquid spreads
farther and can spill off the plate onto the ground.

## Attribution

This example follows the metered-outlet experiment in
[Viscous Honey Pouring](https://github.com/real2worlds2real/scene_demos/tree/bf4903a40dbddf76593eae1391368cb42152596d/simulation/honey)
by Shutian Zheng, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui
and Ruihai Wu. The arm key poses and presentation clock were calibrated against
the two motion tracks and retiming used by the authors' final render.
