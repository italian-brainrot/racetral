#!/usr/bin/env python3
"""Regression tests for the impact-video scenario generator."""
from __future__ import annotations

import math
import unittest

from tools import impact_videos as impact


class ImpactScenarioTests(unittest.TestCase):
    def test_wall_velocity_and_yaw_are_45_degrees(self) -> None:
        for model in impact.POLE_MODELS:
            with self.subTest(model=model):
                setup = impact.wall_setup(model)
                velocity = setup["velocity"]
                self.assertAlmostEqual(math.hypot(velocity[0], velocity[2]), 6.0)
                self.assertAlmostEqual(abs(velocity[0]), abs(velocity[2]))
                self.assertLess(velocity[0], 0.0)
                self.assertLess(velocity[2], 0.0)
                rotation = setup["rotation"]
                self.assertAlmostEqual(rotation[1], math.sin(math.pi / 8))
                self.assertAlmostEqual(rotation[3], math.cos(math.pi / 8))
                # At nominal contact, the nearest actual mesh vertex reaches
                # the near face of the wall.
                self.assertAlmostEqual(
                    setup["contact_z"] + setup["rotated_min_z"],
                    impact.WALL_HALF_THICKNESS,
                )
                self.assertEqual(setup["reference_tick"], 42)
                self.assertEqual(setup["final_tick"], 66)

    def test_pole_timing_uses_actual_front_vertex(self) -> None:
        for model in impact.POLE_MODELS:
            with self.subTest(model=model):
                minimum_z, _ = impact.rotated_z_extrema(model, 0.0)
                expected_center_z = impact.POLE_RADIUS - minimum_z
                distance = impact.POLE_MODELS[model]["start_z"] - expected_center_z
                self.assertAlmostEqual(
                    impact.pole_timing(model)["contact_tick"],
                    distance / impact.IMPACT_SPEED * impact.TICK_RATE,
                )

    def test_scenarios_capture_every_tick_and_reuse_settings(self) -> None:
        for kind in impact.SCENARIOS:
            for model in impact.POLE_MODELS:
                for variant in impact.VARIANTS:
                    with self.subTest(kind=kind, model=model, variant=variant):
                        scenario, metadata = impact.make_scenario(kind, model, variant)
                        frames = metadata["frames"]
                        self.assertEqual(len(frames), metadata["final_tick"] + 1)
                        self.assertEqual(
                            [frame["tick"] for frame in frames],
                            list(range(metadata["final_tick"] + 1)),
                        )
                        screenshots = [
                            command
                            for command in scenario["commands"]
                            if command["type"] == "screenshot"
                        ]
                        self.assertEqual(len(screenshots), len(frames))
                        model_spawn = next(
                            command
                            for command in scenario["commands"]
                            if command["type"] == "spawn_model"
                        )
                        pole_spawn = impact.base_spawns(model, variant)[2]
                        self.assertEqual(model_spawn["settings"], pole_spawn["settings"])
                        self.assertEqual(model_spawn["variant"], variant)
                        if kind == "wall45":
                            self.assertEqual(model_spawn["body"]["rotation"], metadata["initial_rotation_xyzw"])
                            self.assertEqual(
                                model_spawn["body"]["linear_velocity"],
                                metadata["initial_velocity"],
                            )

    def test_nonuniform_capture_intervals_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            impact.make_scenario("wall45", "light_aircraft", "vbd_mesh", capture_every=4)

    def test_drawtext_escaping(self) -> None:
        self.assertEqual(
            impact.escape_drawtext("a:b%c,d'e\\f"),
            "a\\:b\\%c\\,d\\'e\\\\f",
        )


if __name__ == "__main__":
    unittest.main()
