# Contributing to Newton Samples

Contributions are currently limited to Nvidians only.

## Contributor Expectations

1. Examples must come with tests to verify their correctness automatically.
2. Examples must run against the **latest minor version** of Newton.
3. Examples must be continually updated to resolve any detected vulnerabilities.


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
- The full GPU suite against both the locked Newton version and Newton `main`.
  GPU runs start once copy-pr-bot has copied the vetted PR commit.

Testing Newton `main` on PRs surfaces upcoming API and behavior changes before
merge. The nightly run repeats the Newton `main` GPU suite on both platforms and
opens issues for failing samples.


## Remediation Process

1. When your contribution falls out of compliance we will open a Github issue and assign it to you.
2. After 7, 14, and 21 days of no remediation we will ping the issue.
3. After 28 days of no remediation the contribution will be removed from Newton Samples. You may request an extension in the Github issue.
