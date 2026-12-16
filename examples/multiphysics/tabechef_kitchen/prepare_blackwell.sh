#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build only the planner extensions for sm_120. Keep the stock install and locks intact.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 ORIGINAL_TABECHEF CU128_TOOLCHAIN NEW_CHECKOUT" >&2
    exit 2
fi
original=$(realpath "$1")
cuda=$(realpath "$2")
root=$(realpath -m "$3")
pin=d16c749500a071e7f43db6ad4172310e138346f7
curobo=0a50de1ba72db304195d59d9d0b1ed269696047f
wheel="$original/planner/nvidia_curobo-0.7.7-cp310-cp310-linux_x86_64.whl"
locked="$original/planner/.venv"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME UV_PROJECT_ENVIRONMENT
test "$(git -C "$original" rev-parse HEAD)" = "$pin"
test -x "$original/.venv/bin/python" && test -x "$locked/bin/python"
printf 'e0bc3f97b2048185db6c674dbda9c9d6083068f08fc1aa328c2abf8bfc6deb8d  %s\n' "$wheel" | sha256sum -c -
"$cuda/bin/python" -c 'import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.__version__ == "2.7.1+cu128" and torch.cuda.get_device_capability() == (12, 0); print(torch.cuda.get_device_name())'
"$cuda/bin/nvcc" --version | grep -F 'release 12.8,'

# Exclusive mkdir: errors and retries never overwrite an existing installation.
mkdir -- "$root"
git clone --quiet --local --no-checkout "$original" "$root"
git -C "$root" checkout --quiet --detach "$pin"
ln -s "$original/.venv" "$root/.venv"
# The optional renderer is installed under the original checkout (possibly later).
ln -s "$original/.rtx" "$root/.rtx"
build="$root/env/blackwell-build"
mkdir -p "$build"/{unpacked,src/curobo/curobolib/cpp,wheelhouse}
"$locked/bin/python" -m wheel unpack -d "$build/unpacked" "$wheel"
unpacked="$build/unpacked/nvidia_curobo-0.7.7"
cd "$build"
cpp=src/curobo/curobolib/cpp
cp "$unpacked"/curobo/curobolib/cpp/* "$cpp/"
fetch() {
    gh api -H 'Accept: application/vnd.github.raw+json' "repos/NVlabs/curobo/contents/$1?ref=$curobo" > "$1"
    printf '%s  %s\n' "$2" "$1" | sha256sum -c -
}
fetch setup.py e80a5c5fbbbe8acf8dbcb20aa551bbc23cf45b89ff7eff0a4a146fa37ce1cf0e
fetch "$cpp/check_cuda.h" 46848842a45fdc535c9a6784912a3bbe2ac9dcf858c3192f393170022b4f7c39
fetch "$cpp/cuda_precisions.h" 7942db90395149138c2f0a13bfe8e60016d3fdf9dfe697b4bfe74b38c379387a
fetch "$cpp/helper_math.h" 6520a4fb82705d44abdfc23e3155f986dfbef06f517545d910ca3366f21be214
(
    export CUDA_HOME="$cuda" PATH="$cuda/nvvm/bin:$cuda/bin:$PATH"
    export CPATH="$cuda/targets/x86_64-linux/include${CPATH:+:$CPATH}"
    export CC=/usr/bin/gcc CXX=/usr/bin/g++ TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
    "$cuda/bin/python" setup.py build_ext --build-lib "$build/rebuilt"
) > build.log 2>&1 || { echo "Build failed: $build/build.log" >&2; exit 1; }
outputs=("$build"/rebuilt/curobo/curobolib/*.so)
test "${#outputs[@]}" -eq 5
cp "${outputs[@]}" "$unpacked/curobo/curobolib/"
"$locked/bin/python" -m wheel pack --build-number 1sm120torch271 -d "$build/wheelhouse" "$unpacked"

# Reuse the exact dependency trees read-only; replace only the planner's Torch
# stack and its ABI-dependent cuRobo extensions in the new checkout.
vp="$root/planner/.venv"
"$cuda/bin/python" -m venv --without-pip "$vp"
sp=lib/python3.10/site-packages
link_dep() {
    case "$1" in *.dist-info) cp -rL "$1" "$vp/$sp/" ;; *) ln -s "$1" "$vp/$sp/" ;; esac
}
for f in "$locked/$sp/"*; do
    case "${f##*/}" in curobo|nvidia*|torch*|functorch|triton*|sympy*|*.pth|_virtualenv*|__pycache__) continue ;; esac
    link_dep "$f"
done
for f in "$cuda/$sp"/{nvidia,torch,torchgen,functorch,triton,sympy,torch-*.dist-info,triton-*.dist-info,sympy-*.dist-info,nvidia_*-*.dist-info}; do
    case "${f##*/}" in nvidia_curobo*) continue ;; esac
    if [[ -e "$f" ]]; then link_dep "$f"; fi
done
uv --no-cache pip install --offline --no-deps --python "$vp/bin/python" "$build"/wheelhouse/*.whl
uv pip check --python "$vp/bin/python"
"$vp/bin/python" -c 'import torch, warp, curobo; from curobo.curobolib import geom_cu, kinematics_fused_cu, lbfgs_step_cu, line_search_cu, tensor_step_cu; assert warp.__version__ == "1.0.0" and curobo.__version__ == "0.7.7"; print(torch.ones(1, device="cuda").item(), torch.__version__)'
printf 'Ready. Pass --original-assets %q to the kitchen collector.\n' "$root"
