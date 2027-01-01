use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        mpsc::{self, Receiver, TryRecvError},
    },
};

use bevy::{
    ecs::observer::On,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use racetral_physics::{Body, BodyId, Quat, RevoluteJointId, Shape, Vec3, World};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    action::AppAction,
    physics::PhysicsWorld,
    rendering::{CameraPose, CameraTransform, OffscreenTarget, SpawnVisual},
};

#[derive(Clone, Debug, Deserialize)]
pub struct Scenario {
    #[serde(default = "default_scenario_name")]
    pub name: String,
    #[serde(default = "default_tick_rate")]
    pub tick_rate: f32,
    #[serde(default = "default_gravity")]
    pub gravity: [f32; 3],
    #[serde(default)]
    pub camera: CameraPose,
    #[serde(default)]
    pub commands: Vec<HarnessCommand>,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            name: default_scenario_name(),
            tick_rate: default_tick_rate(),
            gravity: default_gravity(),
            camera: CameraPose::default(),
            commands: Vec::new(),
        }
    }
}

fn default_scenario_name() -> String {
    "headless".to_string()
}

fn default_tick_rate() -> f32 {
    120.0
}

fn default_gravity() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

impl Scenario {
    pub fn gravity_vector(&self) -> Result<Vec3, String> {
        let gravity = Vec3::from(self.gravity);
        if !gravity.is_finite() {
            return Err("scenario gravity must be finite".into());
        }
        if !self.tick_rate.is_finite() || self.tick_rate <= 0.0 {
            return Err("scenario tick_rate must be finite and greater than zero".into());
        }
        Ok(gravity)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessCommand {
    Spawn(SpawnCommand),
    AddRevoluteJoint(RevoluteJointSpec),
    Step {
        #[serde(default = "default_step_ticks")]
        ticks: u32,
        /// Torques applied before each fixed step in this command.
        #[serde(default)]
        torques: Vec<TorqueSpec>,
    },
    Snapshot {
        path: Option<PathBuf>,
    },
    Screenshot {
        path: PathBuf,
    },
    SetCamera {
        position: [f32; 3],
        target: [f32; 3],
    },
    Clear,
    /// Navigate to the main menu. This is an application command, not a
    /// physics command, and is useful in headless menu scenarios.
    ShowMainMenu,
    ShowTests,
    SelectTest {
        id: String,
    },
    /// Select and start a test in one command.
    RunTest {
        id: String,
    },
    /// Start the test selected by `select_test`.
    StartTest,
    /// Invoke the same action as an on-screen button with this ID.
    Activate {
        id: String,
    },
    Pause,
    Resume,
    Restart,
    Back,
    /// Wait until the active test has advanced by `ticks` fixed steps. The
    /// test player continues to run while this command is pending.
    WaitForTest {
        ticks: u32,
    },
    Quit,
}

fn default_step_ticks() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize)]
pub struct TorqueSpec {
    /// Scenario body ID to torque.
    pub body: String,
    /// World-space torque in Newton metres.
    pub torque: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct RevoluteJointSpec {
    pub body_a: String,
    pub body_b: String,
    /// Anchor in body A's local coordinates.
    pub anchor_a_local: [f32; 3],
    /// Anchor in body B's local coordinates.
    pub anchor_b_local: [f32; 3],
    /// Axle in body A's local coordinates.
    pub axis_a_local: [f32; 3],
    /// Axle in body B's local coordinates.
    pub axis_b_local: [f32; 3],
}

impl RevoluteJointSpec {
    pub(crate) fn add(
        &self,
        names: &HashMap<String, BodyId>,
        physics: &mut PhysicsWorld,
    ) -> Result<RevoluteJointId, String> {
        let body_a = resolve_body_id(names, &self.body_a)?;
        let body_b = resolve_body_id(names, &self.body_b)?;
        physics.add_revolute_joint(
            body_a,
            body_b,
            Vec3::from(self.anchor_a_local),
            Vec3::from(self.anchor_b_local),
            Vec3::from(self.axis_a_local),
            Vec3::from(self.axis_b_local),
        )
    }
}

fn resolve_body_id(names: &HashMap<String, BodyId>, name: &str) -> Result<BodyId, String> {
    names
        .get(name)
        .copied()
        .ok_or_else(|| format!("unknown body id '{name}'"))
}

pub(crate) fn apply_step_torques(
    torques: &[TorqueSpec],
    names: &HashMap<String, BodyId>,
    physics: &mut PhysicsWorld,
) -> Result<(), String> {
    for spec in torques {
        let body = resolve_body_id(names, &spec.body)?;
        physics.apply_torque(body, Vec3::from(spec.torque))?;
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
pub struct SpawnCommand {
    pub id: String,
    pub shape: ShapeSpec,
    #[serde(default)]
    pub body: BodySpec,
    #[serde(default = "default_color")]
    pub color: [f32; 4],
}

fn default_color() -> [f32; 4] {
    [0.25, 0.55, 0.95, 1.0]
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ShapeSpec {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
    Capsule { radius: f32, half_height: f32 },
    Cylinder { radius: f32, half_height: f32 },
}

impl ShapeSpec {
    pub(crate) fn to_shape(&self) -> Result<Shape, String> {
        match *self {
            Self::Box { half_extents } => Shape::box_with_half_extents(Vec3::from(half_extents)),
            Self::Sphere { radius } => Shape::sphere(radius),
            Self::Capsule {
                radius,
                half_height,
            } => Shape::capsule(radius, half_height),
            Self::Cylinder {
                radius,
                half_height,
            } => Shape::cylinder(radius, half_height),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct BodySpec {
    #[serde(rename = "static", alias = "is_static")]
    pub is_static: bool,
    pub mass: f32,
    pub position: [f32; 3],
    /// Quaternion in XYZW order.
    pub rotation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
}

impl Default for BodySpec {
    fn default() -> Self {
        Self {
            is_static: false,
            mass: 1.0,
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
        }
    }
}

impl SpawnCommand {
    pub(crate) fn build_body(&self) -> Result<Body, String> {
        let shape = self.shape.to_shape()?;
        let spec = &self.body;
        let position = Vec3::from(spec.position);
        let rotation = Quat::from_xyzw(
            spec.rotation[0],
            spec.rotation[1],
            spec.rotation[2],
            spec.rotation[3],
        );
        let mut body = if spec.is_static {
            Body::static_body(&self.id, shape, position, rotation)?
        } else {
            Body::new(&self.id, shape, position, rotation, spec.mass)?
        };
        body.linear_velocity = Vec3::from(spec.linear_velocity);
        body.angular_velocity = Vec3::from(spec.angular_velocity);
        body.friction = spec.friction;
        body.restitution = spec.restitution;
        body.linear_damping = spec.linear_damping;
        body.angular_damping = spec.angular_damping;
        body.gravity_scale = spec.gravity_scale;
        body.validate_properties()?;
        if self
            .color
            .iter()
            .any(|component| !component.is_finite() || !(0.0..=1.0).contains(component))
        {
            return Err(format!(
                "body '{}' color components must be in 0..=1",
                self.id
            ));
        }
        Ok(body)
    }
}

/// Owns the in-engine control script and asynchronous screenshot state.
#[derive(Resource)]
pub struct Harness {
    pub scenario_name: String,
    pub fixed_dt: f32,
    pub output_dir: PathBuf,
    pub commands: VecDeque<HarnessCommand>,
    pub names: HashMap<String, BodyId>,
    pub done: bool,
    pub error: Option<String>,
    pub waiting_for_screenshot: bool,
    pub pending_screenshot: Option<PathBuf>,
    pub render_enabled: bool,
    /// True for the manually pumped, no-OS-window executable loop.
    pub headless: bool,
    /// Interactive scenarios stay alive after their command queue is empty.
    /// Windowed mode always uses this; headless scenarios finish automatically.
    pub wait_for_commands: bool,
    /// Set when an automation command should not be followed by a playback
    /// tick in the same frame. This makes screenshot/snapshot ordering exact.
    pub skip_playback: bool,
    /// True while a TestPlayer scenario is running or paused. Headless
    /// scenarios use this to avoid exiting between automation commands.
    pub playback_active: bool,
    wait_until_tick: Option<u64>,
    screenshot_receiver: Option<Mutex<Receiver<Result<PathBuf, String>>>>,
}

impl Harness {
    pub fn new(scenario: Scenario, output_dir: PathBuf) -> Result<Self, String> {
        scenario.gravity_vector()?;
        Ok(Self {
            scenario_name: scenario.name,
            fixed_dt: 1.0 / scenario.tick_rate,
            output_dir,
            commands: scenario.commands.into(),
            names: HashMap::new(),
            done: false,
            error: None,
            waiting_for_screenshot: false,
            pending_screenshot: None,
            render_enabled: true,
            headless: true,
            wait_for_commands: false,
            skip_playback: false,
            playback_active: false,
            wait_until_tick: None,
            screenshot_receiver: None,
        })
    }

    pub fn resolve_path(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.output_dir.join(path)
        }
    }

    pub fn fail(&mut self, error: String) {
        if self.error.is_none() {
            self.error = Some(error.clone());
            emit(json!({"type": "error", "message": error}));
        }
        self.done = true;
        self.waiting_for_screenshot = false;
        self.screenshot_receiver = None;
        self.pending_screenshot = None;
        self.wait_until_tick = None;
        self.playback_active = false;
    }

    /// Poll the observer channel after a manually pumped Bevy frame.
    pub fn poll_screenshot(&mut self) {
        if !self.waiting_for_screenshot {
            return;
        }
        let message = self
            .screenshot_receiver
            .as_ref()
            .map(|receiver| receiver.lock().expect("screenshot channel lock").try_recv());
        match message {
            Some(Ok(Ok(path))) => {
                self.waiting_for_screenshot = false;
                self.screenshot_receiver = None;
                self.pending_screenshot = None;
                emit(json!({"type": "screenshot", "path": path}));
            }
            Some(Ok(Err(error))) => self.fail(error),
            Some(Err(TryRecvError::Empty)) => {}
            Some(Err(TryRecvError::Disconnected)) => {
                self.fail("screenshot observer disconnected".into());
            }
            None => self.fail("screenshot channel is missing".into()),
        }
    }
}

pub fn emit(value: Value) {
    println!("RACETRAL_EVENT {value}");
}

pub fn snapshot_json(world: &World) -> Value {
    let bodies = world
        .bodies()
        .map(|body| {
            let shape = match body.shape {
                Shape::Box { half_extents } => json!({
                    "type": "box",
                    "half_extents": vec_array(half_extents),
                }),
                Shape::Sphere { radius } => json!({"type": "sphere", "radius": radius}),
                Shape::Capsule { radius, half_height } => json!({
                    "type": "capsule",
                    "radius": radius,
                    "half_height": half_height,
                }),
                Shape::Cylinder { radius, half_height } => json!({
                    "type": "cylinder",
                    "radius": radius,
                    "half_height": half_height,
                }),
            };
            json!({
                "id": body.name,
                "body_id": body.id.get(),
                "shape": shape,
                "static": body.is_static,
                "mass": body.mass,
                "position": vec_array(body.position),
                "rotation_xyzw": [body.rotation.x, body.rotation.y, body.rotation.z, body.rotation.w],
                "linear_velocity": vec_array(body.linear_velocity),
                "angular_velocity": vec_array(body.angular_velocity),
                "friction": body.friction,
                "restitution": body.restitution,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "scenario": "physics",
        "tick": world.tick,
        "body_count": world.len(),
        "broad_phase_candidate_pairs": world.broad_phase_candidate_pairs,
        "gravity": vec_array(world.gravity),
        "bodies": bodies,
    })
}

fn vec_array(vector: Vec3) -> [f32; 3] {
    [vector.x, vector.y, vector.z]
}

fn save_captured(image: &Image, path: &Path) -> Result<PathBuf, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create screenshot directory: {error}"))?;
    }
    let format = image::ImageFormat::from_path(path)
        .map_err(|error| format!("unsupported screenshot extension: {error}"))?;
    let dynamic = image
        .clone()
        .try_into_dynamic()
        .map_err(|error| format!("cannot convert captured image: {error}"))?;
    dynamic
        .save_with_format(path, format)
        .map_err(|error| format!("cannot save screenshot '{}': {error}", path.display()))?;
    Ok(path.to_path_buf())
}

pub struct HarnessPlugin;

impl Plugin for HarnessPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<SpawnVisual>()
            .add_message::<CameraTransform>()
            .add_systems(Update, run_harness);
    }
}

fn send_action(harness: &mut Harness, actions: &mut MessageWriter<AppAction>, action: AppAction) {
    harness.wait_for_commands = true;
    harness.skip_playback = true;
    actions.write(action);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_harness(
    mut commands: Commands,
    mut harness: ResMut<Harness>,
    mut physics: ResMut<PhysicsWorld>,
    mut spawn_events: MessageWriter<SpawnVisual>,
    mut camera_events: MessageWriter<CameraTransform>,
    mut actions: MessageWriter<AppAction>,
    target: Option<Res<OffscreenTarget>>,
) {
    if harness.done || harness.waiting_for_screenshot {
        return;
    }
    harness.skip_playback = false;

    // A wait command is consumed when it is first seen. While it is pending,
    // the test player is allowed to advance on subsequent frames.
    if let Some(target_tick) = harness.wait_until_tick {
        if !harness.playback_active {
            harness.fail("test completed before wait_for_test finished".into());
            return;
        }
        if physics.tick < target_tick {
            return;
        }
        harness.wait_until_tick = None;
        emit(json!({"type": "wait_for_test_complete", "tick": physics.tick}));
    }

    let Some(command) = harness.commands.pop_front() else {
        // Scripted headless runs finish at the end of their queue. Windowed
        // mode instead remains on the current menu until the user closes it.
        if (harness.headless && !harness.playback_active) || !harness.wait_for_commands {
            harness.done = true;
            emit(json!({"type": "complete", "scenario": harness.scenario_name}));
        }
        return;
    };
    if !matches!(&command, HarnessCommand::WaitForTest { .. }) {
        harness.skip_playback = true;
    }

    let result: Result<(), String> = (|| {
        match command {
            HarnessCommand::Spawn(spec) => {
                if harness.names.contains_key(&spec.id) {
                    return Err(format!("duplicate body id '{}'", spec.id));
                }
                let body = spec.build_body()?;
                let shape = spec.shape.to_shape()?;
                let color = spec.color;
                let name = spec.id.clone();
                let body_id = physics.spawn(body)?;
                harness.names.insert(name.clone(), body_id);
                spawn_events.write(SpawnVisual {
                    body_id,
                    shape,
                    color,
                });
                emit(json!({
                    "type": "spawned",
                    "id": name,
                    "body_id": body_id.get(),
                }));
            }
            HarnessCommand::AddRevoluteJoint(spec) => {
                let joint = spec.add(&harness.names, &mut physics)?;
                emit(json!({
                    "type": "joint_added",
                    "id": joint.get(),
                    "body_a": spec.body_a,
                    "body_b": spec.body_b,
                }));
            }
            HarnessCommand::Step { ticks, torques } => {
                for _ in 0..ticks {
                    apply_step_torques(&torques, &harness.names, &mut physics)?;
                    physics.step(harness.fixed_dt);
                }
                emit(json!({
                    "type": "stepped",
                    "ticks": ticks,
                    "tick": physics.tick,
                }));
            }
            HarnessCommand::Snapshot { path } => {
                let snapshot = snapshot_json(&physics.0);
                let path = path.map(|path| harness.resolve_path(&path));
                if let Some(path) = &path {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent).map_err(|error| {
                            format!("cannot create snapshot directory: {error}")
                        })?;
                    }
                    let contents = serde_json::to_vec_pretty(&snapshot)
                        .map_err(|error| format!("cannot encode snapshot: {error}"))?;
                    fs::write(path, contents).map_err(|error| {
                        format!("cannot write snapshot '{}': {error}", path.display())
                    })?;
                }
                let mut event = json!({"type": "snapshot", "state": snapshot});
                if let Some(path) = path {
                    event["path"] = json!(path);
                }
                emit(event);
            }
            HarnessCommand::Screenshot { path } => {
                if !harness.render_enabled {
                    let path = harness.resolve_path(&path);
                    emit(json!({
                        "type": "screenshot_skipped",
                        "path": path,
                        "reason": "physics-only mode",
                    }));
                    return Ok(());
                }
                let target_image = target
                    .as_ref()
                    .and_then(|target| target.image.clone())
                    .ok_or_else(|| {
                        "screenshot requested in physics-only mode or before renderer startup"
                            .to_string()
                    })?;
                let path = harness.resolve_path(&path);
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("cannot create screenshot directory: {error}"))?;
                }
                let (sender, receiver) = mpsc::channel();
                harness.screenshot_receiver = Some(Mutex::new(receiver));
                harness.pending_screenshot = Some(path.clone());
                harness.waiting_for_screenshot = true;
                let observer_path = path.clone();
                commands.spawn(Screenshot::image(target_image)).observe(
                    move |captured: On<ScreenshotCaptured>| {
                        let image = captured.image.clone();
                        let result = save_captured(&image, &observer_path);
                        let _ = sender.send(result);
                    },
                );
                emit(json!({
                    "type": "screenshot_requested",
                    "path": path,
                }));
            }
            HarnessCommand::SetCamera { position, target } => {
                let pose = CameraPose { position, target };
                if !Vec3::from(position).is_finite() || !Vec3::from(target).is_finite() {
                    return Err("camera position and target must be finite".into());
                }
                camera_events.write(CameraTransform { pose });
                emit(json!({
                    "type": "camera_set",
                    "position": position,
                    "target": target,
                }));
            }
            HarnessCommand::Clear => {
                physics.clear();
                harness.names.clear();
                emit(json!({"type": "cleared"}));
            }
            HarnessCommand::ShowMainMenu => {
                send_action(&mut harness, &mut actions, AppAction::ShowMainMenu);
            }
            HarnessCommand::ShowTests => {
                send_action(&mut harness, &mut actions, AppAction::ShowTests);
            }
            HarnessCommand::SelectTest { id } => {
                send_action(&mut harness, &mut actions, AppAction::SelectTest(id));
            }
            HarnessCommand::RunTest { id } => {
                send_action(&mut harness, &mut actions, AppAction::RunTest(id));
            }
            HarnessCommand::StartTest => {
                send_action(&mut harness, &mut actions, AppAction::StartTest);
            }
            HarnessCommand::Activate { id } => {
                send_action(&mut harness, &mut actions, AppAction::Activate(id));
            }
            HarnessCommand::Pause => {
                send_action(&mut harness, &mut actions, AppAction::Pause);
            }
            HarnessCommand::Resume => {
                send_action(&mut harness, &mut actions, AppAction::Resume);
            }
            HarnessCommand::Restart => {
                send_action(&mut harness, &mut actions, AppAction::Restart);
            }
            HarnessCommand::Back => {
                send_action(&mut harness, &mut actions, AppAction::Back);
            }
            HarnessCommand::WaitForTest { ticks } => {
                if !harness.playback_active {
                    return Err("wait_for_test requires an active physics test".into());
                }
                if ticks > 0 {
                    harness.wait_until_tick = Some(physics.tick.saturating_add(u64::from(ticks)));
                    emit(json!({
                        "type": "wait_for_test",
                        "target_tick": harness.wait_until_tick,
                    }));
                }
            }
            HarnessCommand::Quit => {
                harness.done = true;
                emit(json!({"type": "quit"}));
            }
        }
        Ok(())
    })();

    if let Err(error) = result {
        harness.fail(error);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenario_deserializes_shapes_and_body_properties() {
        let scenario: Scenario = serde_json::from_str(
            r#"{
                "tick_rate": 60,
                "commands": [{
                    "type": "spawn",
                    "id": "ball",
                    "shape": {"type": "sphere", "radius": 0.5},
                    "body": {"mass": 2.0, "position": [0, 2, 0]}
                }]
            }"#,
        )
        .unwrap();
        assert_eq!(scenario.tick_rate, 60.0);
        let HarnessCommand::Spawn(spawn) = &scenario.commands[0] else {
            panic!("expected spawn command");
        };
        assert_eq!(spawn.body.mass, 2.0);
    }
}
