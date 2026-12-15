# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ..example_revo3_cat_cradle import Example
from ..video import _find_ffmpeg, _mp4_stream, record_video


def test_save_video_argument():
    parser = Example.create_parser()
    assert parser.parse_args([]).save_video is None
    assert parser.parse_args(["--save-video"]).save_video == Path("revo3-cat-cradle.mp4")
    assert parser.parse_args(["--save-video", "my run.mp4"]).save_video == Path("my run.mp4")
    with pytest.raises(SystemExit):
        parser.parse_args(["--save-video", "movie.usda"])


@pytest.mark.parametrize("options", [["--num-frames", "0"], ["--viewer", "usd"], ["--paused"], ["--benchmark"]])
def test_reject_invalid_recording(options):
    parser = Example.create_parser()
    args = parser.parse_args(["--save-video", *options])
    with pytest.raises(SystemExit) as exc:
        record_video(Example, args, parser)
    assert exc.value.code == 2


def test_video_stream_round_trip_and_failed_replacement(tmp_path):
    try:
        ffmpeg = _find_ffmpeg()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    output = tmp_path / "new folder" / "animation.mp4"
    frames = np.zeros((3, 32, 48, 3), dtype=np.uint8)
    for i in range(len(frames)):
        frames[i, :, :, i] = 255
    with _mp4_stream(ffmpeg, output, 48, 32, 30) as stream:
        for frame in frames:
            stream.write(frame.data)
    decoded = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    np.testing.assert_allclose(np.frombuffer(decoded, np.uint8).reshape(frames.shape), frames, atol=5)

    original = output.read_bytes()
    with pytest.raises(ValueError, match="validation failed"), _mp4_stream(ffmpeg, output, 48, 32, 30) as stream:
        stream.write(frames[0].data)
        raise ValueError("validation failed")
    assert output.read_bytes() == original
    assert list(output.parent.iterdir()) == [output]
