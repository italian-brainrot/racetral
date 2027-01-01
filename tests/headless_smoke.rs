use std::{fs, process::Command};

use serde_json::Value;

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
