"""Regression tests for the soft-wheel benchmark scenario generator."""
from __future__ import annotations

import unittest

from tools.benchmark_soft_wheels import make_scenario


class SoftWheelBenchmarkTests(unittest.TestCase):
    def test_command_contains_attached_wheel_configuration(self) -> None:
        scenario = make_scenario(8, "shape_matching", 12)
        command = scenario["commands"][0]
        self.assertEqual(command["type"], "benchmark_soft_wheel")
        self.assertEqual(command["count"], 8)
        self.assertEqual(command["ticks"], 12)
        self.assertEqual(command["variant"], "shape_matching")
        self.assertEqual(command["wheel_settings"]["radial_segments"], 32)
        self.assertEqual(command["wheel_settings"]["width_rows"], 3)
        self.assertEqual(command["settings"]["max_particles"], 256)
        self.assertEqual(scenario["commands"][-1], {"type": "quit"})

    def test_options_are_forwarded(self) -> None:
        scenario = make_scenario(
            2,
            "vbd_mesh",
            3,
            radius=0.8,
            half_width=0.4,
            mass=80.0,
            friction=0.02,
            contact_stiffness=1200.0,
            max_deflection=0.5,
        )
        command = scenario["commands"][0]
        self.assertEqual(command["radius"], 0.8)
        self.assertEqual(command["half_width"], 0.4)
        self.assertEqual(command["mass"], 80.0)
        self.assertEqual(command["friction"], 0.02)
        self.assertEqual(command["wheel_settings"]["contact_stiffness"], 1200.0)
        self.assertEqual(command["wheel_settings"]["max_deflection_ratio"], 0.5)

    def test_invalid_counts_and_ticks_are_rejected(self) -> None:
        for count in (0, 257):
            with self.subTest(count=count), self.assertRaises(ValueError):
                make_scenario(count, "vbd_mesh", 1)
        with self.assertRaises(ValueError):
            make_scenario(1, "vbd_mesh", 0)
        with self.assertRaises(ValueError):
            make_scenario(1, "not_a_variant", 1)


if __name__ == "__main__":
    unittest.main()
