# Contributing to Newton Samples

This project accepts contributions from NVIDIANs only.

## Contributor Expectations

1. Examples must come with tests to verify their correctness automatically.
2. Examples must run and pass their tests against both the **locked dependencies** and **Newton `main`**.
3. Examples must be continually updated to resolve any detected vulnerabilities.

PR CI checks examples against the locked dependencies installed by `uv sync --locked`
in the [CPU](.github/workflows/quality.yml) and [GPU](.github/workflows/tests.yml)
workflows. The [nightly workflow](.github/workflows/newton-main.yml) also checks
examples against the latest Newton `main` every night. An example is flagged as
broken if it fails to run or pass its tests against `main`, and an issue is
assigned to its maintainers as described below.


## Sample Layout

Each sample lives in its own folder, which holds everything that belongs to it:

```
examples/<topic>/<example_folder>/
  __init__.py
  example_<sample>.py   # run with: uv run -m examples <sample>
  README.md             # usage, configuration, and validation
  images/               # screenshots referenced by README.md
  tests/
    __init__.py
    test_<sample>.py
```

Add a card for the sample to the table in the top-level [README](README.md#examples).


## Registering as a Contributor

To register as a contributor, please add your sample's folder to [`.github/CODEOWNERS`](.github/CODEOWNERS) with your GitHub handle, for example `/examples/<topic>/<example_folder>/ @your-handle`. This is how you identify yourself as a maintainer for your example. When the nightly run against Newton `main` fails, the issue is assigned to the owners of the failing sample.

For example, the existing sample and a newly contributed sample would look like:

```text
# Existing sample
/examples/multiphysics/franka_pulley_mechanical_advantage/ @felixmey
# New sample: replace the topic, example folder, and handle with your own
/examples/rigid_body/my_new_example/ @your-handle
```

PR CI checks every sample, including existing ones. Each sample must live at
`examples/<topic>/<example_folder>/` with its `example_*.py` entry point directly
inside that folder. Tests, images, and other supporting files belong inside the
same folder. Only `examples/__init__.py`, `examples/__main__.py`, and topic-level
`__init__.py` files are allowed outside sample folders.

Each sample must have an exact, root-anchored folder entry with a trailing `/`
and at least one GitHub owner in CODEOWNERS, as shown above. A wildcard or
topic-wide rule does not satisfy this check.


## Compliance Checks

Every PR runs `.github/scripts/check_examples.py` over the whole repository.
Run it locally before opening a PR:

```bash
uv run python .github/scripts/check_examples.py
```

It verifies that:

- Each sample follows the layout above, has a CODEOWNERS entry, and has
  `tests/test_*.py`.
- Each Python file starts with the NVIDIA SPDX header (any year or year range);
  adapted upstream files keep their upstream line in addition:
  ```python
  # SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  # SPDX-License-Identifier: Apache-2.0
  ```
  Workflow and script files (`.yml`, `.yaml`, `.sh`, `.ps1`) need an SPDX
  copyright and `Apache-2.0` license line.
- Each sample has a `README.md` that shows an image from its `images/` folder.
- Images in `images/` are PNG, JPEG, GIF, or WebP with a **4:3** aspect ratio
  (for example 1280x960), and every image is referenced by a README.
- The top-level README has a card for each sample that links to its README and
  shows its preview image.
- Every relative link and `#heading` anchor in Markdown files resolves.


## Continuous Integration

PRs and pushes to `main` run the following on Linux and Windows:

- CPU tests on Python 3.11 and 3.12 against the locked Newton version, and on
  Python 3.12 against Newton `main`.
- The GPU suite against both the locked Newton version and Newton `main`.
  The same tests run on PRs, pushes to `main`, and nightly runs. GPU runs start
  once copy-pr-bot has copied the vetted PR commit.

Testing Newton `main` on PRs surfaces upcoming API and behavior changes before
merge. A Newton `main` failure fails the PR only for samples the PR changes, or
for every sample when shared files change (`conftest.py`, `pyproject.toml`,
`uv.lock`, or the `examples` package `__init__.py`/`__main__.py` files).
Failures in other samples appear as warnings; the nightly run tracks them.
Tests against the locked Newton version must always pass.

Dependabot opens weekly PRs (Mondays, 06:00 UTC) for Python dependencies in
`uv.lock` and for GitHub Actions. Minor and patch updates are grouped into one
PR. Copy-pr-bot automatically starts GPU CI for ready Dependabot PRs with
verified commits. If a PR needs manual approval, a maintainer can comment
`/ok to test <sha>`.

### Test Time Budget

Each sample's tests (setup, call, and teardown combined) must finish within
**3 minutes** on the Linux GPU runner (RTX PRO 6000) with the locked Newton
version. The run prints a per-sample timing table. A sample over the budget
produces a warning; it fails when a sample takes more than **twice** the budget
(6 minutes). Treat a warning as a request to shorten the tests: a cold kernel
cache can cause a one-off overrun, but repeated warnings need a fix. Check
locally with:

```bash
uv run --locked pytest --sample-time-budget 180
```


## Remediation Process

The nightly run tests every sample against Newton `main` on Linux and Windows.
The following steps are automated:

1. When a sample fails, an issue labeled `nightly-failure` is opened and
   assigned to the sample's CODEOWNERS. Later failures add comments.
2. After 7, 14, and 21 days without remediation, the maintainers are pinged
   on the issue.
3. After 28 days without remediation, a PR that removes the sample is opened
   and linked from the issue.

The issue closes automatically once the nightly run passes on all platforms,
which stops the process. To request an extension, reply on the issue; a
repository maintainer adds the `remediation-extended` label to pause the
process and removes it to resume.
