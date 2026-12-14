# Newton Samples

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CPU tests and quality](https://github.com/NVIDIA/newton-samples/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/NVIDIA/newton-samples/actions/workflows/quality.yml?query=branch%3Amain)
[![GPU tests](https://github.com/NVIDIA/newton-samples/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/NVIDIA/newton-samples/actions/workflows/tests.yml?query=branch%3Amain)
[![GPU tests with Newton main](https://github.com/NVIDIA/newton-samples/actions/workflows/newton-main.yml/badge.svg?branch=main)](https://github.com/NVIDIA/newton-samples/actions/workflows/newton-main.yml?query=branch%3Amain)

Newton Samples is a collection of complex physics simulation samples from
the NVIDIA Developer Technology team built with [Newton](https://github.com/newton-physics/newton), the
GPU-accelerated physics simulation engine built on
[NVIDIA Warp](https://github.com/NVIDIA/warp). The samples demonstrate how to
combine Newton's solvers, robotics tools, and multiphysics coupling in complete
simulation scenes.

This repository builds on the
[examples in the Newton repository](https://github.com/newton-physics/newton#examples).
For the engine's API and user guides, see the
[Newton documentation](https://newton-physics.github.io/newton/stable/).

## Requirements

- Python 3.11 or newer; Python 3.12 is recommended for the locked environment.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for environment setup.
- An NVIDIA GPU with a compatible driver is recommended for CUDA acceleration.
- A working graphics display for the interactive OpenGL viewer.
- Internet access and Git on `PATH` to download robot assets on first use.
- On Windows, the [Microsoft Visual C++ 2015-2022 Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
  (x64), which MuJoCo requires.

The project declares `newton[examples]>=1.7.0` as its dependency. The included
lockfile pins versions of Newton, Warp, MuJoCo, MuJoCo Warp, and the viewer
dependencies for reproducible setup. Examples must run and pass their tests
against both the **locked dependencies** (checked in PR CI) and **Newton `main`**
(checked nightly). An example is flagged as broken if it fails to run or pass
its tests against `main`. See the
[nightly workflow](.github/workflows/newton-main.yml) and
[remediation process](CONTRIBUTING.md#remediation-process).
See Newton's [installation guide](https://newton-physics.github.io/newton/stable/guide/installation.html)
for detailed platform, GPU, and driver requirements.

## Quickstart

Clone the repository and install the locked dependencies:

```bash
git clone https://github.com/NVIDIA/newton-samples.git
cd newton-samples
uv sync --locked --python 3.12
```

Choose a sample below for launch instructions, configuration, and validation.

## Examples

<table width="100%">
  <tr>
    <td colspan="3"><h3>Multiphysics</h3></td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="examples/multiphysics/franka_pulley_mechanical_advantage/README.md">
        <img width="100%" src="examples/multiphysics/franka_pulley_mechanical_advantage/images/preview.jpg" alt="Franka robot grasping a cable end beside a block-and-tackle pulley mechanism and guided load">
      </a>
    </td>
    <td align="center" width="33%">
      <a href="examples/multiphysics/industrial_lamination/README.md">
        <img width="100%" src="examples/multiphysics/industrial_lamination/images/preview.jpg" alt="UR5e robot applying laminate to a curved windshield with a deformable roller">
      </a>
    </td>
    <td align="center" width="33%">
      <a href="examples/multiphysics/revo3_ycb_tactile_grasp/README.md">
        <img width="100%" src="examples/multiphysics/revo3_ycb_tactile_grasp/images/preview.png" alt="Simulated contact force over time for the five fingertips grasping a YCB apple">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="examples/multiphysics/franka_pulley_mechanical_advantage/README.md">Franka Pulley Mechanical Advantage</a>
    </td>
    <td align="center" width="33%">
      <a href="examples/multiphysics/industrial_lamination/README.md">Industrial Lamination</a>
    </td>
    <td align="center" width="33%">
      <a href="examples/multiphysics/revo3_ycb_tactile_grasp/README.md">Revo3 YCB Tactile Grasp</a>
    </td>
  </tr>
</table>

## Contributing

This project accepts contributions from NVIDIANs only. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

The sample code is licensed under [Apache 2.0](LICENSE.md). Dependencies and
downloaded assets retain their respective licenses. The example runner includes
code adapted from Newton with its upstream copyright headers preserved.
[Third-party notices](THIRD_PARTY_NOTICES.md) document the included code,
dependencies, and downloaded assets.
