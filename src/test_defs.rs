//! Programmatic built-in scenes for tests that are cumbersome to write as
//! large JSON files. The parameters mirror the standalone physics regressions.

use crate::{
    harness::{
        BodySpec, HarnessCommand, RevoluteJointSpec, Scenario, ShapeSpec, SpawnCommand, TorqueSpec,
    },
    rendering::CameraPose,
};

pub const CUBE_BENCHMARK_STEPS: u32 = 60;
pub const CAR_TOTAL_STEPS: u32 = 360;

fn spawn(
    id: impl Into<String>,
    shape: ShapeSpec,
    body: BodySpec,
    color: [f32; 4],
) -> HarnessCommand {
    HarnessCommand::Spawn(SpawnCommand {
        id: id.into(),
        shape,
        body,
        color,
    })
}

fn body(position: [f32; 3], mass: f32, friction: f32) -> BodySpec {
    BodySpec {
        position,
        mass,
        friction,
        ..BodySpec::default()
    }
}

fn joint(
    body_a: &str,
    body_b: &str,
    anchor_a_local: [f32; 3],
    anchor_b_local: [f32; 3],
    axis_a_local: [f32; 3],
    axis_b_local: [f32; 3],
) -> HarnessCommand {
    HarnessCommand::AddRevoluteJoint(RevoluteJointSpec {
        body_a: body_a.to_string(),
        body_b: body_b.to_string(),
        anchor_a_local,
        anchor_b_local,
        axis_a_local,
        axis_b_local,
    })
}

/// The same 10 × 10 × 10 lattice used by `cube_benchmark` and the cube
/// regression test. Generating it here avoids checking in a thousand nearly
/// identical JSON spawn commands.
pub fn cube_benchmark_scenario() -> Scenario {
    let mut commands = vec![spawn(
        "floor",
        ShapeSpec::Box {
            half_extents: [20.0, 0.5, 20.0],
        },
        BodySpec {
            is_static: true,
            position: [0.0, -0.5, 0.0],
            ..BodySpec::default()
        },
        [0.22, 0.25, 0.3, 1.0],
    )];

    for z in 0..10 {
        for y in 0..10 {
            for x in 0..10 {
                commands.push(spawn(
                    format!("cube-{x}-{y}-{z}"),
                    ShapeSpec::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    body(
                        [
                            (x as f32 - 4.5) * 1.02,
                            0.5 + y as f32 * 1.02,
                            (z as f32 - 4.5) * 1.02,
                        ],
                        1.0,
                        0.8,
                    ),
                    [0.28, 0.52, 0.88, 1.0],
                ));
            }
        }
    }
    commands.push(HarnessCommand::Step {
        ticks: CUBE_BENCHMARK_STEPS,
        torques: Vec::new(),
    });

    Scenario {
        name: "cube-benchmark".to_string(),
        tick_rate: 120.0,
        gravity: [0.0, -9.81, 0.0],
        camera: CameraPose {
            position: [18.0, 14.0, 22.0],
            target: [0.0, 4.0, 0.0],
        },
        commands,
    }
}

/// The four-wheel rear-torque regression from `crates/physics/tests/vehicle.rs`.
/// The two chassis torque entries intentionally mirror the two rear-wheel
/// reaction torques in that test; the world accumulates them before each step.
pub fn car_scenario() -> Scenario {
    let chassis_position = [0.0, 0.65, 0.0];
    let wheel_positions = [
        [-0.75, 0.4, -0.85],
        [-0.75, 0.4, 0.85],
        [0.75, 0.4, -0.85],
        [0.75, 0.4, 0.85],
    ];
    let mut commands = vec![
        spawn(
            "floor",
            ShapeSpec::Box {
                half_extents: [30.0, 0.5, 30.0],
            },
            BodySpec {
                is_static: true,
                position: [0.0, -0.5, 0.0],
                friction: 1.0,
                ..BodySpec::default()
            },
            [0.22, 0.25, 0.3, 1.0],
        ),
        spawn(
            "chassis",
            ShapeSpec::Box {
                half_extents: [1.1, 0.1, 0.55],
            },
            body(chassis_position, 500.0, 0.8),
            [0.95, 0.45, 0.16, 1.0],
        ),
    ];

    for (index, position) in wheel_positions.into_iter().enumerate() {
        commands.push(spawn(
            format!("wheel-{index}"),
            ShapeSpec::Cylinder {
                radius: 0.4,
                half_height: 0.15,
            },
            BodySpec {
                rotation: [
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                ],
                ..body(position, 12.0, 1.0)
            },
            [0.12, 0.14, 0.18, 1.0],
        ));
        commands.push(joint(
            "chassis",
            &format!("wheel-{index}"),
            [
                position[0] - chassis_position[0],
                position[1] - chassis_position[1],
                position[2] - chassis_position[2],
            ],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ));
    }

    let rear_torques = vec![
        TorqueSpec {
            body: "wheel-0".to_string(),
            torque: [0.0, 0.0, -1000.0],
        },
        TorqueSpec {
            body: "wheel-1".to_string(),
            torque: [0.0, 0.0, -1000.0],
        },
        TorqueSpec {
            body: "chassis".to_string(),
            torque: [0.0, 0.0, 1000.0],
        },
        TorqueSpec {
            body: "chassis".to_string(),
            torque: [0.0, 0.0, 1000.0],
        },
    ];
    commands.push(HarnessCommand::Step {
        ticks: 90,
        torques: rear_torques,
    });
    commands.push(HarnessCommand::Step {
        ticks: CAR_TOTAL_STEPS - 90,
        torques: Vec::new(),
    });

    Scenario {
        name: "car-rear-wheel-torque".to_string(),
        tick_rate: 120.0,
        gravity: [0.0, -9.81, 0.0],
        camera: CameraPose {
            // Wide enough to keep the car visible from the starting line to
            // the end of the 360-tick driving regression.
            position: [10.0, 8.0, 20.0],
            target: [10.0, 0.6, 0.0],
        },
        commands,
    }
}
