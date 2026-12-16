# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the same Newton GL frames as the interactive tactile grasp."""

import os
import shutil
import subprocess
import sys
from contextlib import closing
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import examples

from .dynamics import DT


def _ffmpeg():
    if exe := shutil.which("ffmpeg"):
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("MP4 export needs FFmpeg on PATH or 'uv run --locked --with imageio-ffmpeg'.") from exc


def _frames(sample, count):
    pixels = None
    for _ in range(count):
        if not sample.viewer.is_running():
            raise RuntimeError("GL viewer closed before the recording finished")
        sample.step()
        sample.render()
        pixels = sample.viewer.get_frame(output=pixels, render_ui=False)
        yield pixels.numpy()


def _encode(exe, frames, output):
    first = next(frames)
    height, width, _ = first.shape
    cmd = [
        exe, "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(round(1 / DT)), "-i", "pipe:0", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]  # fmt: skip
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in chain((first,), frames):
                encoder.stdin.write(frame)
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg stopped accepting frames; see its error above.") from exc
    if encoder.returncode:
        raise RuntimeError(f"FFmpeg exited with code {encoder.returncode}")


def record_mp4(example_class, parser, args):
    path = args.mp4
    if path.suffix.lower() != ".mp4" or path.is_dir() or args.num_frames < 1:
        parser.error("--mp4 requires a .mp4 filename and a positive --num-frames")
    if args.viewer != "gl" or args.paused or args.benchmark is not False:
        parser.error("--mp4 records the unpaused GL viewer; omit --viewer, --paused and --benchmark")
    try:
        exe = _ffmpeg()
    except RuntimeError as exc:
        parser.error(str(exc))
    if sys.platform == "linux" and not os.environ.get("DISPLAY"):
        import pyglet

        pyglet.options["headless"] = True  # Select EGL before the GL viewer imports pyglet.window.
    parser.set_defaults(headless=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        movie = Path(tmp) / "recording.mp4"
        viewer, args = examples.init(parser)
        with closing(viewer):
            viewer.hide_loading_splash()
            sample = example_class(viewer, args)
            _encode(exe, _frames(sample, args.num_frames), movie)
            if args.test:
                sample.test_final()
        movie.replace(path)
    print(f"Saved {args.num_frames} frames at {round(1 / DT)} fps to {path.resolve()}")
