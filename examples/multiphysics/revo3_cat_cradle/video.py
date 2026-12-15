# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream an offscreen Revo3 simulation to an MP4 without storing individual frames."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

import newton.viewer
import warp as wp

import examples


def mp4_path(value):
    path = Path(value)
    if path.suffix.lower() != ".mp4" or path.is_dir():
        raise argparse.ArgumentTypeError("expected an MP4 filename ending in .mp4")
    return path


def _find_ffmpeg():
    if executable := shutil.which("ffmpeg"):
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("Install FFmpeg or use 'uv run --locked --with imageio-ffmpeg' to save an MP4.") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


@contextmanager
def _mp4_stream(executable, output, width, height, fps):
    output.parent.mkdir(parents=True, exist_ok=True)
    # Only replace the destination after the simulation, validation and encoder succeed.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / "recording.mp4"
        command = [
            executable,
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin as stream:
                    yield stream
            except BrokenPipeError as exc:
                raise RuntimeError(f"FFmpeg stopped while encoding {output} (exit {encoder.wait()})") from exc
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg could not finish {output} (exit {encoder.returncode})")
        movie.replace(output)


def record_video(example_class, args, parser):
    if args.num_frames < 1:
        parser.error("--save-video requires at least one frame")
    if args.viewer not in ("gl", "null") or args.paused or args.benchmark is not False:
        parser.error("--save-video is an offline export; use gl or null without --paused or --benchmark")
    try:
        ffmpeg = _find_ffmpeg()
    except RuntimeError as exc:
        parser.error(str(exc))
    examples._apply_warp_config(parser, args)
    if args.quiet:
        wp.config.log_level = max(wp.config.log_level, wp.LOG_WARNING)
    if sys.platform == "linux" and not os.environ.get("DISPLAY"):
        import pyglet

        # Set this before ViewerGL imports pyglet.gl and tries to open an X11 shadow window.
        pyglet.options["headless"] = True

    width, height = 1200, 900
    with wp.ScopedDevice(args.device or wp.get_device()):
        viewer = newton.viewer.ViewerGL(
            width=width, height=height, headless=True, enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE
        )
        with closing(viewer):
            example = example_class(viewer, args)
            fps = example.sim.config.fps
            pixels = wp.empty((height, width, 3), dtype=wp.uint8, device=viewer.device)
            with _mp4_stream(ffmpeg, args.save_video, width, height, fps) as stream:
                for _ in range(args.num_frames):
                    example.render()
                    stream.write(viewer.get_frame(output=pixels, render_ui=False).numpy().data)
                    example.step()
                if args.test:
                    example.test_final()
    print(f"Saved {args.num_frames} frames at {fps} fps to {args.save_video.resolve()}")
