# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from unittest.mock import Mock

import numpy as np
import pytest

from .. import video
from ..example_revo3_ycb_tactile_grasp import Example


@pytest.mark.parametrize(
    "options",
    [["--mp4", "bad.usd"], ["--mp4", "ok.mp4", "--num-frames", "0"], ["--save-video", "ok.mp4", "--viewer", "usd"]],
)
def test_reject_invalid_video_options(options):
    parser = Example.create_parser()
    with pytest.raises(SystemExit) as exc:
        video.record_mp4(Example, parser, parser.parse_args(options))
    assert exc.value.code == 2


def test_encode_frames_in_simulation_order(tmp_path):
    try:
        ffmpeg = video._ffmpeg()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    colors = np.eye(3, dtype=np.uint8) * 255
    sample = Mock()

    def render():
        frame = np.full((32, 32, 3), colors[sample.step.call_count - 1], dtype=np.uint8)
        sample.viewer.get_frame.return_value.numpy.return_value = frame

    sample.render.side_effect = render
    target = tmp_path / "grasp.mp4"
    video._encode(ffmpeg, video._frames(sample, 3), target)
    raw = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(target), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(3, 32, 32, 3)
    np.testing.assert_allclose(frames.mean(axis=(1, 2)), colors, atol=5)


def test_failed_validation_preserves_video(tmp_path, monkeypatch):
    target = tmp_path / "existing.mp4"
    target.write_bytes(b"previous recording")
    parser = Example.create_parser()
    args = parser.parse_args(["--mp4", str(target), "--test"])
    viewer, sample = Mock(), Mock()
    sample.test_final.side_effect = ValueError("incomplete grasp")
    monkeypatch.setattr(video, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(video.examples, "init", lambda _: (viewer, args))
    monkeypatch.setattr(video, "_encode", lambda _exe, _frames, path: path.write_bytes(b"new recording"))
    monkeypatch.setenv("DISPLAY", ":test")
    with pytest.raises(ValueError, match="incomplete grasp"):
        video.record_mp4(lambda *_: sample, parser, args)
    viewer.close.assert_called_once()
    assert target.read_bytes() == b"previous recording"
    assert list(tmp_path.iterdir()) == [target]
