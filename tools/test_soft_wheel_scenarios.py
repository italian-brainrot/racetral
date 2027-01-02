#!/usr/bin/env python3
"""Regression tests for deterministic soft-wheel scenario generation."""
from __future__ import annotations

import math
import unittest

from tools.soft_wheel_scenarios import VARIANTS, capture_scenario, setup_for


class SoftWheelScenarioTests(unittest.TestCase):
    def test_capture_schedule_and_torque_are_aligned(self) -> None:
        for kind, final_tick, torque in (
            ("drop_ramp", 600, 220.0),
            ("bumpy", 720, 500.0),
        ):
            for variant in VARIANTS:
                with self.subTest(kind=kind, variant=variant):
                    scenario, metadata = capture_scenario(kind, variant, stride=4)
                    frames = metadata["frames"]
                    self.assertEqual(metadata["final_tick"], final_tick)
                    self.assertEqual(metadata["torque"], torque)
                    self.assertEqual(
                        [frame["tick"] for frame in frames],
                        list(range(0, final_tick + 1, 4)),
                    )
                    screenshots = [
                        command
                        for command in scenario["commands"]
                        if command["type"] == "screenshot"
                    ]
                    self.assertEqual(
                        [command["path"] for command in screenshots],
                        [frame["path"] for frame in frames],
                    )
                    self.assertEqual(
                        len(
                            [
                                command
                                for command in scenario["commands"]
                                if command["type"] == "follow_camera"
                            ]
                        ),
                        len(frames),
                    )
                    steps = [
                        command
                        for command in scenario["commands"]
                        if command["type"] == "step"
                    ]
                    self.assertTrue(steps)
                    for step in steps:
                        self.assertGreater(step["ticks"], 0)
                        self.assertEqual(step["torques"], metadata["torque_specs"])
                        self.assertEqual(step["torques"][0]["torque"][2], -torque)
                    snapshots = [
                        command
                        for command in scenario["commands"]
                        if command["type"] == "snapshot"
                    ]
                    self.assertTrue(snapshots)
                    self.assertTrue(
                        all(command["include_particles"] for command in snapshots)
                    )
                    self.assertEqual(
                        snapshots[-1]["path"],
                        f"snapshots/tick-{final_tick:04d}.json",
                    )
                    self.assertEqual(scenario["commands"][-1], {"type": "quit"})

    def test_visual_scenario_geometry(self) -> None:
        drop_commands, drop_metadata = setup_for("drop_ramp", "shape_matching")
        ramp = next(
            command for command in drop_commands if command.get("id") == "ramp-30"
        )
        self.assertAlmostEqual(
            2.0 * math.asin(ramp["body"]["rotation"][2]), math.pi / 6.0
        )
        core = next(
            command for command in drop_commands if command.get("id") == "wheel-core"
        )
        self.assertAlmostEqual(
            core["visual_shape"]["radius"] / core["shape"]["radius"],
            0.46,
        )
        self.assertEqual(drop_metadata["torque"], 220.0)

        bumpy_commands, bumpy_metadata = setup_for("bumpy", "particle_xpbd")
        self.assertEqual(bumpy_metadata["final_tick"], 720)
        self.assertEqual(bumpy_metadata["torque"], 500.0)
        self.assertEqual(
            len(
                [
                    command
                    for command in bumpy_commands
                    if command.get("id", "").startswith("spike-")
                ]
            ),
            24,
        )
        floor = next(command for command in bumpy_commands if command.get("id") == "floor")
        self.assertEqual(floor["body"]["friction"], 0.12)

    def test_invalid_scenario_options_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            capture_scenario("drop_ramp", "shape_matching", stride=0)
        with self.assertRaises(ValueError):
            setup_for("unknown", "shape_matching")
        with self.assertRaises(ValueError):
            setup_for("drop_ramp", "unknown")


if __name__ == "__main__":
    unittest.main()
