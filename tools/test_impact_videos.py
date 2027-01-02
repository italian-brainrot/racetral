#!/usr/bin/env python3
"""Regression tests for the impact-video scenario generator."""
from __future__ import annotations

import math
import unittest

from tools import impact_videos as impact


class ImpactScenarioTests(unittest.TestCase):
    def test_wall_velocity_yaw_and_gravity(self) -> None:
        for model in impact.POLE_MODELS:
            with self.subTest(model=model):
                setup = impact.wall_setup(model)
                velocity = setup["velocity"]
                self.assertAlmostEqual(
                    math.hypot(velocity[0], velocity[2]), impact.WALL_IMPACT_SPEED
                )
                self.assertAlmostEqual(abs(velocity[0]), abs(velocity[2]))
                self.assertLess(velocity[0], 0.0)
                self.assertLess(velocity[2], 0.0)
                self.assertEqual(setup["start"][1], impact.MODEL_START_HEIGHT)
                rotation = setup["rotation"]
                self.assertAlmostEqual(rotation[1], math.sin(math.pi / 8))
                self.assertAlmostEqual(rotation[3], math.cos(math.pi / 8))
                # At nominal contact, the nearest actual mesh vertex reaches
                # the near face of the wall.
                self.assertAlmostEqual(
                    setup["contact_z"] + setup["rotated_min_z"],
                    impact.WALL_HALF_THICKNESS,
                )
                self.assertEqual(setup["contact_tick"], 10.0)
                self.assertEqual(setup["reference_tick"], 12)
                self.assertEqual(setup["final_tick"], 36)

    def test_pole_timing_uses_actual_front_vertex(self) -> None:
        for model in impact.POLE_MODELS:
            with self.subTest(model=model):
                minimum_z, _ = impact.rotated_z_extrema(model, 0.0)
                expected_center_z = impact.POLE_RADIUS - minimum_z
                distance = impact.POLE_MODELS[model]["start_z"] - expected_center_z
                self.assertAlmostEqual(
                    impact.pole_timing(model)["contact_tick"],
                    distance / impact.POLE_IMPACT_SPEED * impact.TICK_RATE,
                )
                self.assertEqual(
                    impact.pole_timing(model)["reference_tick"],
                    impact.POLE_MODELS[model]["capture_tick"],
                )

    def test_scenarios_are_dynamic_gravity_driven_fixed_captures(self) -> None:
        for kind in impact.SCENARIOS:
            for model in impact.POLE_MODELS:
                for variant in impact.VARIANTS:
                    with self.subTest(kind=kind, model=model, variant=variant):
                        scenario, metadata = impact.make_scenario(kind, model, variant)
                        self.assertEqual(scenario["gravity"], [0, -9.81, 0])
                        self.assertEqual(metadata["gravity_scale"], 1.0)
                        self.assertEqual(
                            metadata["start_height_m"], impact.MODEL_START_HEIGHT
                        )
                        frames = metadata["frames"]
                        ticks = [frame["tick"] for frame in frames]
                        self.assertEqual(ticks, sorted(set(ticks)))
                        self.assertEqual(ticks[0], 0)
                        self.assertEqual(ticks[-1], metadata["final_tick"])
                        self.assertEqual(
                            len(frames), metadata["captured_frame_count"]
                        )
                        self.assertEqual(
                            metadata["frame_count"],
                            sum(frame["playback_repeat"] for frame in frames),
                        )
                        quantum = impact.playback_quantum(ticks)
                        self.assertEqual(metadata["playback_quantum"], quantum)
                        for current, following in zip(frames, frames[1:]):
                            delta = following["tick"] - current["tick"]
                            self.assertEqual(delta % quantum, 0)
                            self.assertEqual(
                                current["playback_repeat"], delta // quantum
                            )
                        self.assertEqual(
                            frames[-1]["playback_repeat"],
                            impact.FINAL_HOLD_FRAMES,
                        )
                        screenshots = [
                            command
                            for command in scenario["commands"]
                            if command["type"] == "screenshot"
                        ]
                        self.assertEqual(len(screenshots), len(frames))
                        snapshots = [
                            command
                            for command in scenario["commands"]
                            if command["type"] == "snapshot"
                        ]
                        self.assertEqual(
                            {command["path"] for command in snapshots},
                            {"rest.json", "impact.json", "final.json"},
                        )
                        self.assertTrue(
                            all(command["include_particles"] for command in snapshots)
                        )
                        self.assertFalse(
                            any(
                                command["type"] == "set_deformation_damping"
                                for command in scenario["commands"]
                            )
                        )
                        model_spawn = next(
                            command
                            for command in scenario["commands"]
                            if command["type"] == "spawn_model"
                        )
                        pole_spawn = impact.base_spawns(model, variant)[2]
                        self.assertEqual(
                            model_spawn["settings"], pole_spawn["settings"]
                        )
                        self.assertEqual(model_spawn["variant"], variant)
                        self.assertEqual(model_spawn["body"]["gravity_scale"], 1.0)
                        self.assertEqual(
                            model_spawn["body"]["position"][1],
                            impact.MODEL_START_HEIGHT,
                        )
                        self.assertFalse(model_spawn["body"].get("static", False))
                        camera = metadata["camera"]
                        self.assertTrue(
                            camera["position"][0] != camera["target"][0]
                            or camera["position"][2] != camera["target"][2],
                            "impact cameras must show pitch/roll as well as yaw",
                        )
                        if kind == "wall45":
                            self.assertEqual(
                                model_spawn["body"]["rotation"],
                                metadata["initial_rotation_xyzw"],
                            )
                            self.assertEqual(
                                model_spawn["body"]["linear_velocity"],
                                metadata["initial_velocity"],
                            )
                            self.assertEqual(
                                metadata["impact_speed_m_s"],
                                impact.WALL_IMPACT_SPEED,
                            )

    def test_shared_schedule_has_identical_playback_repeats(self) -> None:
        for kind in impact.SCENARIOS:
            schedules = []
            for variant in impact.VARIANTS:
                _, metadata = impact.make_scenario(kind, "classic_coupe", variant)
                schedules.append(
                    [
                        (frame["tick"], frame["playback_repeat"])
                        for frame in metadata["frames"]
                    ]
                )
            self.assertTrue(all(schedule == schedules[0] for schedule in schedules))

    def test_off_grid_key_ticks_use_a_valid_playback_quantum(self) -> None:
        timing = impact.wall_setup("classic_coupe")
        timing.update({"reference_tick": 13, "final_tick": 41})
        _, metadata = impact.make_scenario(
            "wall45",
            "classic_coupe",
            "vbd_mesh",
            capture_every=4,
            timing_override=timing,
        )
        ticks = [frame["tick"] for frame in metadata["frames"]]
        quantum = impact.playback_quantum(ticks)
        self.assertEqual(metadata["playback_quantum"], quantum)
        self.assertIn(13, ticks)
        self.assertIn(41, ticks)
        for current, following in zip(metadata["frames"], metadata["frames"][1:]):
            delta = following["tick"] - current["tick"]
            self.assertEqual(delta % quantum, 0)
            self.assertEqual(current["playback_repeat"], delta // quantum)
        with self.assertRaises(ValueError):
            impact.make_scenario(
                "wall45",
                "classic_coupe",
                "vbd_mesh",
                capture_every=7,
                timing_override=timing,
            )

    def test_geometry_delta_detects_local_particle_motion(self) -> None:
        def state(position: list[float]) -> dict:
            bounds = {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}
            return {
                "soft_bodies": [
                    {
                        "particle_center": [0.0, 0.0, 0.0],
                        "current_aabb": bounds,
                        "particle_aabb": bounds,
                        "particle_positions": [position],
                    }
                ]
            }

        delta = impact.geometry_delta(state([1.0, 0.0, 0.0]), state([0.0, 0.0, 0.0]))
        self.assertEqual(delta["center"], 0.0)
        self.assertEqual(delta["aabb"], 0.0)
        self.assertEqual(delta["particle"], 1.0)

    def test_drawtext_escaping(self) -> None:
        self.assertEqual(
            impact.escape_drawtext("a:b%c,d'e\\f"),
            "a\\:b\\%c\\,d\\'e\\\\f",
        )


if __name__ == "__main__":
    unittest.main()
