#!/usr/bin/env python3
"""Generate deterministic soft-wheel visual scenarios and capture commands."""
from __future__ import annotations

import math
from pathlib import Path

VARIANTS = ("vbd_mesh", "particle_xpbd", "shape_matching")
TICK_RATE = 120
SQRT_HALF = math.sqrt(0.5)
WHEEL_ROTATION = [SQRT_HALF, 0.0, 0.0, SQRT_HALF]
# Keep the presentation rim aligned with INNER in make_soft_wheel.py.
RIM_RADIUS_RATIO = 0.46


def deformation_settings() -> dict:
    return {
        "target_spacing": 0.5,
        "max_particles": 256,
        "iterations": 3,
        "substeps": 1,
        "stiffness": 0.5,
        "damping": 0.1,
        "collision_enabled": True,
        "collision_vertex_limit": 4096,
    }


def wheel_settings(
    *,
    stiffness: float = 500.0,
    max_deflection: float = 0.35,
    segments: int = 32,
    rows: int = 3,
) -> dict:
    return {
        "radial_segments": segments,
        "width_rows": rows,
        "contact_skin": 0.002,
        "max_deflection_ratio": max_deflection,
        "recovery_rate": 8.0,
        "contact_stiffness": stiffness,
        "contact_damping_ratio": 1.0,
        "contact_compliance": 0.25,
        "positional_correction": 0.45,
    }


def box(
    identifier: str,
    half_extents: list[float],
    position: list[float],
    *,
    rotation_z: float = 0.0,
    friction: float = 1.0,
    color: list[float] | None = None,
) -> dict:
    half_angle = math.radians(rotation_z) * 0.5
    return {
        "type": "spawn",
        "id": identifier,
        "shape": {"type": "box", "half_extents": half_extents},
        "body": {
            "static": True,
            "position": position,
            "rotation": [0.0, 0.0, math.sin(half_angle), math.cos(half_angle)],
            "friction": friction,
        },
        "color": color or [0.22, 0.25, 0.3, 1.0],
    }


def ramp_box(
    identifier: str,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    width: float = 4.0,
    thickness: float = 0.12,
    friction: float = 1.0,
    color: list[float] | None = None,
) -> dict:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx))
    nx = -dy / length
    ny = dx / length
    center = [
        (start[0] + end[0]) * 0.5 - nx * thickness * 0.5,
        (start[1] + end[1]) * 0.5 - ny * thickness * 0.5,
        0.0,
    ]
    return box(
        identifier,
        [length * 0.5, thickness * 0.5, width * 0.5],
        center,
        rotation_z=angle,
        friction=friction,
        color=color,
    )


def wheel(
    identifier: str,
    position: list[float],
    *,
    variant: str,
    radius: float = 0.8,
    half_width: float = 0.4,
    mass: float = 80.0,
    friction: float = 1.0,
    angular_velocity: list[float] | None = None,
    settings: dict | None = None,
) -> list[dict]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown wheel variant {variant}")
    core_id = f"{identifier}-core"
    tire_id = f"{identifier}-tire"
    rotation = WHEEL_ROTATION
    core = {
        "type": "spawn",
        "id": core_id,
        "shape": {
            "type": "cylinder",
            "radius": radius,
            "half_height": half_width,
        },
        "visual_shape": {
            "type": "cylinder",
            "radius": radius * RIM_RADIUS_RATIO,
            "half_height": half_width * 1.02,
        },
        "body": {
            "mass": mass,
            "position": position,
            "rotation": rotation,
            "angular_velocity": angular_velocity or [0.0, 0.0, 0.0],
            "friction": friction,
            "angular_damping": 0.35,
        },
        "color": [0.88, 0.91, 0.96, 1.0],
    }
    tire = {
        "type": "spawn_model",
        "id": tire_id,
        "model": "soft_wheel",
        "variant": variant,
        "body": {
            "mass": mass,
            "position": position,
            "rotation": rotation,
        },
        "settings": deformation_settings(),
    }
    attach = {
        "type": "attach_soft_wheel",
        "id": tire_id,
        "body": core_id,
        "settings": settings or wheel_settings(),
    }
    return [core, tire, attach]


def torque(identifier: str, value: float) -> list[dict]:
    return [{"body": f"{identifier}-core", "torque": [0.0, 0.0, -value]}]


def scenario(name: str, camera: dict, commands: list[dict]) -> dict:
    return {
        "name": name,
        "tick_rate": TICK_RATE,
        "gravity": [0.0, -9.81, 0.0],
        "camera": camera,
        "commands": commands,
    }


def drop_ramp_setup(variant: str) -> tuple[list[dict], dict]:
    # The wheel approaches from the left. The ramp rises at 30 degrees and
    # ends at a vertical cliff; the lower floor remains visible below it.
    commands = [
        box("floor", [30.0, 0.5, 8.0], [4.0, -0.5, 0.0], friction=1.0),
    ]
    start_x = 3.0
    length = 4.0
    angle = math.radians(30.0)
    end_x = start_x + length * math.cos(angle)
    end_y = length * math.sin(angle)
    commands.append(
        ramp_box(
            "ramp-30",
            (start_x, 0.0),
            (end_x, end_y),
            width=4.0,
            thickness=0.18,
            friction=1.0,
            color=[0.32, 0.36, 0.42, 1.0],
        )
    )
    commands.append(
        box(
            "cliff",
            [0.12, end_y * 0.5, 2.0],
            [end_x + 0.12, end_y * 0.5, 0.0],
            friction=0.8,
            color=[0.28, 0.31, 0.36, 1.0],
        )
    )
    commands.extend(
        wheel(
            "wheel",
            [-3.0, 4.0, 0.0],
            variant=variant,
            radius=0.8,
            half_width=0.4,
            mass=80.0,
            friction=1.0,
            settings=wheel_settings(stiffness=700.0, max_deflection=0.45, rows=5),
        )
    )
    metadata = {
        "ramp_start_x": start_x,
        "ramp_end_x": end_x,
        "ramp_end_y": end_y,
        "torque": 220.0,
        "final_tick": 600,
        "camera": {"position": [4.0, 3.2, 16.0], "target": [4.0, 1.0, 0.0]},
    }
    return commands, metadata


def bumpy_setup(variant: str) -> tuple[list[dict], dict]:
    commands = [box("floor", [30.0, 0.5, 8.0], [4.0, -0.5, 0.0], friction=0.12)]
    # Paired inclined boxes make a continuous row of triangular spikes. They
    # use the existing rotated-box manifold, so no special terrain renderer or
    # collision path is needed.
    for index in range(12):
        center_x = -2.0 + index * 1.4
        half_base = 0.65
        height = 0.28 + 0.05 * (index % 3)
        commands.append(
            ramp_box(
                f"spike-{index}-left",
                (center_x - half_base, 0.0),
                (center_x, height),
                width=3.0,
                thickness=0.07,
                friction=0.12,
                color=[0.34, 0.30, 0.25, 1.0],
            )
        )
        commands.append(
            ramp_box(
                f"spike-{index}-right",
                (center_x, height),
                (center_x + half_base, 0.0),
                width=3.0,
                thickness=0.07,
                friction=0.12,
                color=[0.34, 0.30, 0.25, 1.0],
            )
        )
    commands.extend(
        wheel(
            "wheel",
            [-4.0, 0.8, 0.0],
            variant=variant,
            radius=0.65,
            half_width=0.3,
            mass=45.0,
            friction=0.8,
            settings=wheel_settings(stiffness=700.0, max_deflection=0.45, rows=3),
        )
    )
    metadata = {
        "torque": 500.0,
        "final_tick": 720,
        "camera": {"position": [2.0, 2.8, 12.0], "target": [2.0, 0.8, 0.0]},
    }
    return commands, metadata


def setup_for(kind: str, variant: str) -> tuple[list[dict], dict]:
    if kind == "drop_ramp":
        return drop_ramp_setup(variant)
    if kind == "bumpy":
        return bumpy_setup(variant)
    raise ValueError(f"unknown scenario {kind}")


def capture_scenario(
    kind: str,
    variant: str,
    *,
    stride: int = 4,
    snapshot_ticks: tuple[int, ...] = (0, 360, 720),
) -> tuple[dict, dict]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    setup, metadata = setup_for(kind, variant)
    final_tick = metadata["final_tick"]
    snapshot_ticks = tuple(t for t in snapshot_ticks if t <= final_tick)
    if final_tick not in snapshot_ticks:
        snapshot_ticks += (final_tick,)
    capture_ticks = list(range(0, final_tick + 1, stride))
    if capture_ticks[-1] != final_tick:
        capture_ticks.append(final_tick)
    commands = list(setup)
    frames = []
    snapshots = []
    current_tick = 0
    torque_value = metadata["torque"]
    for tick in sorted(set(capture_ticks + list(snapshot_ticks))):
        if tick > current_tick:
            commands.append(
                {
                    "type": "step",
                    "ticks": tick - current_tick,
                    "torques": torque("wheel", torque_value),
                }
            )
            current_tick = tick
        if tick in snapshot_ticks:
            name = f"snapshots/tick-{tick:04d}.json"
            commands.append({"type": "snapshot", "path": name, "include_particles": True})
            snapshots.append(name)
        if tick in capture_ticks:
            if kind == "drop_ramp":
                offset = [1.0, 2.4, 7.5]
                target_offset = [1.0, 0.4, 0.0]
            else:
                offset = [0.8, 2.0, 7.0]
                target_offset = [0.8, 0.3, 0.0]
            commands.append(
                {
                    "type": "follow_camera",
                    "body": "wheel-core",
                    "offset": offset,
                    "target_offset": target_offset,
                }
            )
            name = f"frames/frame-{len(frames):04d}.png"
            commands.append({"type": "screenshot", "path": name})
            frames.append({"tick": tick, "path": name})
    commands.append({"type": "quit"})
    result = scenario(f"soft-wheel-{kind}-{variant}", metadata["camera"], commands)
    metadata.update(
        {
            "kind": kind,
            "variant": variant,
            "stride": stride,
            "frames": frames,
            "snapshots": snapshots,
            "final_tick": final_tick,
            "torque_specs": torque("wheel", torque_value),
            "follow_camera": {
                "body": "wheel-core",
                "offset": offset,
                "target_offset": target_offset,
            },
        }
    )
    return result, metadata


if __name__ == "__main__":
    import json

    for kind in ("drop_ramp", "bumpy"):
        for variant in VARIANTS:
            generated, metadata = capture_scenario(kind, variant)
            print(kind, variant, len(generated["commands"]), len(metadata["frames"]))
            print(json.dumps(metadata["camera"]))
