#!/usr/bin/env python3
"""Regression tests for soft-wheel capture validation and playback timing."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.soft_wheel_videos import playback_frames, validate_state


def valid_state() -> dict:
    return {
        "bodies": [{"id": "wheel-core", "position": [1.0, 0.8, 0.0]}],
        "soft_bodies": [
            {
                "id": "wheel-tire",
                "particle_finite": True,
                "render_mesh": {"finite": True},
            }
        ],
    }


class SoftWheelVideoTests(unittest.TestCase):
    def test_state_validation_requires_a_finite_tire(self) -> None:
        validate_state(valid_state(), "drop_ramp", "shape_matching")

        missing_tire = valid_state()
        missing_tire["soft_bodies"] = []
        with self.assertRaisesRegex(RuntimeError, "expected one wheel tire"):
            validate_state(missing_tire, "drop_ramp", "shape_matching")

        invalid_tire = valid_state()
        invalid_tire["soft_bodies"][0]["particle_finite"] = False
        with self.assertRaisesRegex(RuntimeError, "non-finite tire state"):
            validate_state(invalid_tire, "drop_ramp", "shape_matching")

        non_finite = valid_state()
        non_finite["bodies"][0]["position"][1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            validate_state(non_finite, "drop_ramp", "shape_matching")

    def test_state_validation_rejects_out_of_bounds_wheel(self) -> None:
        state = valid_state()
        state["bodies"][0]["position"][1] = -1.0
        with self.assertRaisesRegex(RuntimeError, "scenario bounds"):
            validate_state(state, "bumpy", "vbd_mesh")

    def test_playback_repeats_source_frames_and_holds_final_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            frames = []
            for index, tick in enumerate((0, 4, 8)):
                name = f"frame-{index:04d}.png"
                (directory / name).write_bytes(bytes([index + 1]))
                frames.append({"tick": tick, "path": name})
            playback = playback_frames(
                directory,
                {"frames": frames, "stride": 4},
                output_fps=2,
            )
            self.assertEqual(len(playback), 4)
            self.assertEqual(
                [path.read_bytes() for path in playback],
                [b"\x01", b"\x02", b"\x03", b"\x03"],
            )


if __name__ == "__main__":
    unittest.main()
