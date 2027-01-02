#!/usr/bin/env python3
"""Tests for the direct deformation benchmark scenario generator."""
from __future__ import annotations

import unittest

from tools.benchmark_deformation_direct import make_scenario


class DirectBenchmarkScenarioTests(unittest.TestCase):
    def test_benchmark_command_uses_physics_only_configuration(self) -> None:
        scenario = make_scenario("classic_coupe", 4, "particle_xpbd", 120)
        command = scenario["commands"][0]
        self.assertEqual(command["type"], "benchmark_deformation")
        self.assertEqual(command["count"], 4)
        self.assertEqual(command["ticks"], 120)
        self.assertEqual(command["variant"], "particle_xpbd")
        self.assertEqual(command["spacing"], 6.0)
        self.assertTrue(command["settings"]["collision_enabled"])
        self.assertEqual(scenario["commands"][-1], {"type": "quit"})

    def test_aircraft_spacing_is_larger(self) -> None:
        command = make_scenario("light_aircraft", 1, "vbd_mesh", 1)["commands"][0]
        self.assertEqual(command["spacing"], 12.0)

    def test_invalid_counts_and_ticks_are_rejected(self) -> None:
        for count in (0, 257):
            with self.subTest(count=count), self.assertRaises(ValueError):
                make_scenario("classic_coupe", count, "vbd_mesh", 1)
        with self.assertRaises(ValueError):
            make_scenario("classic_coupe", 1, "vbd_mesh", 0)


if __name__ == "__main__":
    unittest.main()
