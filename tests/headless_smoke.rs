use std::{fs, process::Command};

use racetral_physics::{Quat, Vec3};
use serde_json::Value;

fn body<'a>(state: &'a Value, id: &str) -> &'a Value {
    state["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|body| body["id"] == id)
        .unwrap()
}

fn vec3(value: &Value) -> Vec3 {
    let [x, y, z]: [f32; 3] = serde_json::from_value(value.clone()).unwrap();
    Vec3::new(x, y, z)
}

fn quat(value: &Value) -> Quat {
    let [x, y, z, w]: [f32; 4] = serde_json::from_value(value.clone()).unwrap();
    Quat::from_xyzw(x, y, z, w)
}

fn run_scenario(scenario: &str, render: bool) -> (tempfile::TempDir, std::process::Output) {
    let directory = tempfile::tempdir().unwrap();
    let scenario_path = directory.path().join("scenario.json");
    let output_dir = directory.path().join("output");
    fs::write(&scenario_path, scenario).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_racetral"));
    command
        .arg(if render { "--headless" } else { "--no-render" })
        .arg("--scenario")
        .arg(&scenario_path)
        .arg("--output-dir")
        .arg(&output_dir);
    if render {
        command.arg("--width").arg("320").arg("--height").arg("180");
    }
    let output = command.output().unwrap();
    (directory, output)
}

#[test]
fn physics_only_scenario_produces_a_snapshot() {
    let (directory, output) = run_scenario(
        r#"{
            "tick_rate": 120,
            "commands": [
                {
                    "type": "spawn",
                    "id": "floor",
                    "shape": {"type": "box", "half_extents": [2, 0.5, 2]},
                    "body": {"static": true, "position": [0, -0.5, 0]}
                },
                {
                    "type": "spawn",
                    "id": "ball",
                    "shape": {"type": "sphere", "radius": 0.5},
                    "body": {"position": [0, 2, 0]}
                },
                {"type": "step", "ticks": 120},
                {"type": "snapshot", "path": "state.json"},
                {"type": "quit"}
            ]
        }"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let state: Value =
        serde_json::from_slice(&fs::read(directory.path().join("output/state.json")).unwrap())
            .unwrap();
    assert_eq!(state["tick"], 120);
    let ball = state["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|body| body["id"] == "ball")
        .unwrap();
    assert!(ball["position"][1].as_f64().unwrap() > 0.35);
    assert!(ball["position"][1].as_f64().unwrap() < 0.65);
}

#[test]
fn cylinder_friction_scenario_produces_rolling_and_sliding_states() {
    let (directory, output) =
        run_scenario(include_str!("../scenarios/cylinder_rolling.json"), false);
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let state: Value = serde_json::from_slice(
        &fs::read(directory.path().join("output/cylinder-rolling-state.json")).unwrap(),
    )
    .unwrap();
    let bodies = state["bodies"].as_array().unwrap();
    let grip = bodies
        .iter()
        .find(|body| body["id"] == "grip-cylinder")
        .unwrap();
    let slide = bodies
        .iter()
        .find(|body| body["id"] == "slide-cylinder")
        .unwrap();
    assert_eq!(grip["shape"]["type"], "cylinder");
    assert!(grip["position"][1].as_f64().unwrap() > 0.45);
    assert!(grip["linear_velocity"][0].as_f64().unwrap() > 1.5);
    assert!(
        grip["linear_velocity"][0].as_f64().unwrap()
            > slide["linear_velocity"][0].as_f64().unwrap()
    );
}

#[test]
fn menu_scenario_runs_through_headless_controls() {
    let (directory, output) = run_scenario(include_str!("../scenarios/menu_tests.json"), false);
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let state: Value = serde_json::from_slice(
        &fs::read(directory.path().join("output/sphere-drop-state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(state["tick"], 120);
    let sphere = state["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|body| body["id"] == "sphere")
        .unwrap();
    assert!(sphere["position"][1].as_f64().unwrap().is_finite());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"screen\":\"tests\""));
    assert!(stdout.contains("\"screen\":\"running\""));
    assert!(stdout.contains("screenshot_skipped"));
}

#[test]
fn pause_and_resume_are_controllable_without_a_window() {
    let (directory, output) = run_scenario(
        r#"{
            "commands": [
                {"type": "show_main_menu"},
                {"type": "activate", "id": "tests"},
                {"type": "activate", "id": "test:box-stack"},
                {"type": "wait_for_test", "ticks": 5},
                {"type": "activate", "id": "pause"},
                {"type": "snapshot", "path": "paused.json"},
                {"type": "activate", "id": "pause"},
                {"type": "wait_for_test", "ticks": 5},
                {"type": "snapshot", "path": "resumed.json"},
                {"type": "quit"}
            ]
        }"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let paused: Value =
        serde_json::from_slice(&fs::read(directory.path().join("output/paused.json")).unwrap())
            .unwrap();
    let resumed: Value =
        serde_json::from_slice(&fs::read(directory.path().join("output/resumed.json")).unwrap())
            .unwrap();
    assert_eq!(paused["tick"], 5);
    assert_eq!(resumed["tick"], 10);
}

#[test]
fn run_test_without_wait_runs_to_completion() {
    let (_directory, output) = run_scenario(
        r#"{"commands":[{"type":"run_test","id":"sphere-drop"}]}"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"type\":\"test_completed\""));
    assert!(stdout.contains("\"tick\":240"));
    assert!(stdout.contains("\"type\":\"complete\""));
}

#[test]
fn joint_and_torque_commands_work_in_physics_only_scenarios() {
    let (directory, output) = run_scenario(
        r#"{
            "tick_rate": 120,
            "gravity": [0, 0, 0],
            "commands": [
                {
                    "type": "spawn",
                    "id": "anchor",
                    "shape": {"type": "box", "half_extents": [0.2, 0.2, 0.2]},
                    "body": {"static": true, "position": [0, 0, 0]}
                },
                {
                    "type": "spawn",
                    "id": "wheel",
                    "shape": {"type": "cylinder", "radius": 0.5, "half_height": 0.25},
                    "body": {"mass": 2, "position": [0, 1, 0]}
                },
                {
                    "type": "add_revolute_joint",
                    "body_a": "anchor",
                    "body_b": "wheel",
                    "anchor_a_local": [0, 0, 0],
                    "anchor_b_local": [0, -1, 0],
                    "axis_a_local": [0, 1, 0],
                    "axis_b_local": [0, 1, 0]
                },
                {
                    "type": "step",
                    "ticks": 1,
                    "torques": [{"body": "wheel", "torque": [0, 2, 0]}]
                },
                {"type": "snapshot", "path": "joint-state.json"}
            ]
        }"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let state: Value = serde_json::from_slice(
        &fs::read(directory.path().join("output/joint-state.json")).unwrap(),
    )
    .unwrap();
    let wheel = body(&state, "wheel");
    assert!(wheel["angular_velocity"][1].as_f64().unwrap() > 0.0);
    assert!(String::from_utf8_lossy(&output.stdout).contains("joint_added"));
}

#[test]
fn car_physics_test_drives_with_attached_wheels() {
    let (directory, output) = run_scenario(
        r#"{
            "commands": [
                {"type": "run_test", "id": "car"},
                {"type": "wait_for_test", "ticks": 360},
                {"type": "snapshot", "path": "car-state.json"}
            ]
        }"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let state: Value =
        serde_json::from_slice(&fs::read(directory.path().join("output/car-state.json")).unwrap())
            .unwrap();
    assert_eq!(state["tick"], 360);
    assert_eq!(state["body_count"], 6);
    let chassis = body(&state, "chassis");
    let chassis_position = vec3(&chassis["position"]);
    let chassis_rotation = quat(&chassis["rotation_xyzw"]);
    assert!(chassis_position.x > 1.0);
    assert!((0.55..0.75).contains(&chassis_position.y));

    let anchors = [
        [-0.75, -0.25, -0.85],
        [-0.75, -0.25, 0.85],
        [0.75, -0.25, -0.85],
        [0.75, -0.25, 0.85],
    ];
    let mut max_anchor_error = 0.0_f32;
    let mut min_axle_alignment = 1.0_f32;
    for (index, anchor) in anchors.into_iter().enumerate() {
        let wheel = body(&state, &format!("wheel-{index}"));
        let wheel_position = vec3(&wheel["position"]);
        let wheel_rotation = quat(&wheel["rotation_xyzw"]);
        assert!((0.35..0.45).contains(&wheel_position.y));
        let expected = chassis_position + chassis_rotation * Vec3::from(anchor);
        max_anchor_error = max_anchor_error.max((wheel_position - expected).length());
        let alignment = (chassis_rotation * Vec3::Z).dot(wheel_rotation * Vec3::Y);
        min_axle_alignment = min_axle_alignment.min(alignment);
    }
    assert!(max_anchor_error < 0.02, "anchor error: {max_anchor_error}");
    assert!(
        min_axle_alignment > 0.99,
        "axle alignment: {min_axle_alignment}"
    );
}

#[test]
fn soft_wheel_menu_tests_run_to_completion() {
    for (id, ticks, wheel_count) in [
        ("soft-cylinder-rolling", 240, 1),
        ("soft-car", 360, 4),
        ("soft-dragster", 240, 1),
        ("soft-heavy", 360, 4),
    ] {
        let scenario = format!(r#"{{"commands":[{{"type":"run_test","id":"{id}"}}]}}"#);
        let (_directory, output) = run_scenario(&scenario, false);
        assert!(
            output.status.success(),
            "{id} stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("\"type\":\"test_completed\""), "{id}");
        assert!(stdout.contains(&format!("\"tick\":{ticks}")), "{id}");
        assert!(
            stdout.contains(&format!("\"soft_wheel_count\":{wheel_count}")),
            "{id}"
        );
        assert!(stdout.contains("\"particle_finite\":true"), "{id}");
        assert!(stdout.contains("\"type\":\"complete\""), "{id}");
    }
}

#[test]
fn cube_benchmark_menu_test_reports_its_results() {
    let (_directory, output) = run_scenario(
        r#"{"commands":[{"type":"run_test","id":"cube-benchmark"}]}"#,
        false,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let event = stdout
        .lines()
        .find(|line| line.contains("benchmark_complete"))
        .expect("missing benchmark completion event");
    let event: Value =
        serde_json::from_str(event.strip_prefix("RACETRAL_EVENT ").unwrap()).unwrap();
    assert_eq!(event["steps"], 60);
    assert_eq!(event["body_count"], 1001);
    assert_eq!(event["finite"], true);
    assert!(event["broad_phase_candidate_pairs"].as_u64().unwrap() < 20_000);
    assert!(event["ms_per_step"].as_f64().unwrap() >= 0.0);
}

#[test]
#[ignore = "requires a working headless GPU and PNG readback"]
fn menu_scenario_captures_pngs() {
    let (directory, output) = run_scenario(include_str!("../scenarios/menu_tests.json"), true);
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for name in ["main-menu.png", "tests.png", "sphere-drop.png"] {
        let png = fs::read(directory.path().join("output").join(name)).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 100);
    }
}

#[test]
#[ignore = "requires a working headless GPU and PNG readback"]
fn cube_and_car_tests_capture_pngs() {
    let (directory, output) = run_scenario(
        r#"{
            "commands": [
                {"type": "run_test", "id": "cube-benchmark"},
                {"type": "wait_for_test", "ticks": 60},
                {"type": "screenshot", "path": "cube.png"},
                {"type": "run_test", "id": "car"},
                {"type": "wait_for_test", "ticks": 90},
                {"type": "screenshot", "path": "car.png"},
                {"type": "wait_for_test", "ticks": 270},
                {"type": "screenshot", "path": "car-final.png"},
                {"type": "quit"}
            ]
        }"#,
        true,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for name in ["cube.png", "car.png", "car-final.png"] {
        let png = fs::read(directory.path().join("output").join(name)).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 100);
    }
}

#[test]
#[ignore = "requires a working headless GPU and PNG readback"]
fn offscreen_scenario_captures_a_png() {
    let (directory, output) = run_scenario(
        r#"{
            "commands": [
                {
                    "type": "spawn",
                    "id": "box",
                    "shape": {"type": "box", "half_extents": [0.5, 0.5, 0.5]},
                    "body": {"position": [0, 0, 0]}
                },
                {
                    "type": "set_camera",
                    "position": [3, 2, 4],
                    "target": [0, 0, 0]
                },
                {"type": "screenshot", "path": "frame.png"},
                {"type": "quit"}
            ]
        }"#,
        true,
    );
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let png = fs::read(directory.path().join("output/frame.png")).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert!(png.len() > 100);
}
