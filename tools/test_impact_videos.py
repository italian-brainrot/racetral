#!/usr/bin/env python3
"""Regression tests for the impact-video scenario generator."""
from __future__ import annotations

import math
import unittest

from tools import impact_videos as impact


def _timing(kind: str, model: str) -> dict:
    base = (
        impact.pole_timing(model)
        if kind == "pole"
        else impact.wall_setup(model)
    )
    reference = int(base["reference_tick"])
    settled = reference + 300
    final = settled + impact.SETTLE_HOLD_TICKS
    return {
        "contact_tick": base["contact_tick"],
        "reference_tick": reference,
        "damping_tick": reference,
        "settled_tick": settled,
        "final_tick": final,
        "calibrated_settled_tick": settled,
        "calibrated_final_tick": final,
    }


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

    def test_adaptive_scenarios_preserve_time_and_original_approach(self) -> None:
        for kind in impact.SCENARIOS:
            for model in impact.POLE_MODELS:
                for variant in impact.VARIANTS:
                    with self.subTest(kind=kind, model=model, variant=variant):
                        timing = _timing(kind, model)
                        scenario, metadata = impact.make_scenario(
                            kind, model, variant, timing_override=timing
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
                            {
                                "rest.json",
                                "impact.json",
                                "settled.json",
                                "settle_check.json",
                                "final.json",
                            },
                        )
                        self.assertTrue(
                            all(command["include_particles"] for command in snapshots)
                        )
                        model_spawn = next(
                            command
                            for command in scenario["commands"]
                            if command["type"] == "spawn_model"
                        )
                        pole_spawn = impact.base_spawns(model, variant)[2]
                        # In particular, the capture damping is not baked into
                        # the approach: it is a separate post-impact command.
                        self.assertEqual(
                            model_spawn["settings"], pole_spawn["settings"]
                        )
                        self.assertEqual(model_spawn["variant"], variant)
                        self.assertEqual(model_spawn["body"]["gravity_scale"], 0.0)
                        damping = [
                            command
                            for command in scenario["commands"]
                            if command["type"] == "set_deformation_damping"
                        ]
                        self.assertEqual(len(damping), 1)
                        self.assertEqual(damping[0]["damping"], impact.CAPTURE_DAMPING)
                        impact_frame = next(
                            frame
                            for frame in frames
                            if frame["tick"] == timing["reference_tick"]
                        )
                        impact_screenshot = next(
                            index
                            for index, command in enumerate(scenario["commands"])
                            if command["type"] == "screenshot"
                            and command["path"] == impact_frame["path"]
                        )
                        damping_index = scenario["commands"].index(damping[0])
                        self.assertGreater(damping_index, impact_screenshot)
                        camera = metadata["camera"]
                        self.assertEqual(camera["position"][0], camera["target"][0])
                        self.assertEqual(camera["position"][2], camera["target"][2])
                        self.assertGreater(camera["position"][1], camera["target"][1])
                        if kind == "wall45":
                            self.assertEqual(
                                model_spawn["body"]["rotation"],
                                metadata["initial_rotation_xyzw"],
                            )
                            self.assertEqual(
                                model_spawn["body"]["linear_velocity"],
                                metadata["initial_velocity"],
                            )

    def test_shared_schedule_has_identical_playback_repeats(self) -> None:
        timing = _timing("pole", "classic_coupe")
        schedules = []
        for variant in impact.VARIANTS:
            _, metadata = impact.make_scenario(
                "pole",
                "classic_coupe",
                variant,
                timing_override=timing,
            )
            schedules.append(
                [
                    (frame["tick"], frame["playback_repeat"])
                    for frame in metadata["frames"]
                ]
            )
        self.assertTrue(all(schedule == schedules[0] for schedule in schedules))

    def test_off_grid_key_ticks_use_a_valid_playback_quantum(self) -> None:
        timing = _timing("wall45", "classic_coupe")
        timing.update(
            {
                "settled_tick": 421,
                "final_tick": 661,
                "calibrated_settled_tick": 421,
                "calibrated_final_tick": 661,
            }
        )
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
        self.assertIn(42, ticks)
        self.assertIn(421, ticks)
        self.assertIn(661, ticks)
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

    def test_shared_rest_requires_consecutive_samples(self) -> None:
        def state(tick: int) -> dict:
            bounds = {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}
            return {
                "tick": tick,
                "soft_bodies": [
                    {
                        "particle_velocity_finite": True,
                        "max_particle_speed": 0.0,
                        "particle_center": [0.0, 0.0, 0.0],
                        "current_aabb": bounds,
                        "particle_aabb": bounds,
                        "particle_positions": [[0.0, 0.0, 0.0]],
                    }
                ],
            }

        states = {tick: state(tick) for tick in range(0, 661, 30)}
        self.assertTrue(impact.settling_pair_valid(states, 390, 510))
        states[360]["soft_bodies"][0]["max_particle_speed"] = 1.0
        self.assertFalse(impact.settling_pair_valid(states, 390, 510))

    def test_uncalibrated_scenario_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            impact.make_scenario("pole", "classic_coupe", "vbd_mesh")

    def test_drawtext_escaping(self) -> None:
        self.assertEqual(
            impact.escape_drawtext("a:b%c,d'e\\f"),
            "a\\:b\\%c\\,d\\'e\\\\f",
        )


if __name__ == "__main__":
    unittest.main()
