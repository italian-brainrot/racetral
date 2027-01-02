use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        mpsc::{self, Receiver, TryRecvError},
    },
    time::{Duration, Instant},
};

use bevy::{
    ecs::observer::On,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use racetral_physics::{
    Body, BodyId, DeformationSettings, DeformationVariant, MeshData, Quat, RevoluteJointId, Shape,
    SoftBody, SoftBodyId, SoftWheelSettings, Vec3, World,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    action::AppAction,
    model_rendering::{ModelPartVisualSpawn, SpawnModelVisual},
    physics::{ModelAssets, ModelInstances, PhysicsWorld},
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
    SpawnModel(SpawnModelCommand),
    AttachSoftWheel(AttachSoftWheelCommand),
    Crush(CrushCommand),
    ScaleDeformation(ScaleDeformationCommand),
    ResetDeformation {
        id: String,
    },
    /// Change only the velocity damping rate of an existing soft body.
    /// This is useful for demonstrations that want an undamped approach
    /// followed by a damped settling phase without changing the impact setup.
    SetDeformationDamping {
        id: String,
        damping: f32,
    },
    BenchmarkDeformation(DeformationBenchmarkCommand),
    BenchmarkSoftWheel(SoftWheelBenchmarkCommand),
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
        /// Include every particle position for physics-only settling probes.
        /// Normal snapshots keep the compact diagnostic representation.
        #[serde(default)]
        include_particles: bool,
    },
    Screenshot {
        path: PathBuf,
    },
    SetCamera {
        position: [f32; 3],
        target: [f32; 3],
    },
    /// Place a side/follow camera relative to the current body transform.
    /// This is a presentation command only; it does not affect physics.
    FollowCamera(FollowCameraCommand),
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
pub struct FollowCameraCommand {
    pub body: String,
    /// Camera position relative to the body origin.
    pub offset: [f32; 3],
    /// Look-at target relative to the body origin.
    pub target_offset: [f32; 3],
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

pub(crate) fn attach_soft_wheel_command(
    spec: &AttachSoftWheelCommand,
    names: &HashMap<String, BodyId>,
    physics: &mut World,
) -> Result<(SoftBodyId, usize), String> {
    let body_id = resolve_body_id(names, &spec.body)?;
    let carrier = physics
        .get(body_id)
        .cloned()
        .ok_or_else(|| format!("unknown wheel carrier '{}'", spec.body))?;
    let soft = physics
        .soft_body_named_mut(&spec.id)
        .ok_or_else(|| format!("unknown deformable tire '{}'", spec.id))?;
    soft.attach_wheel(&carrier, spec.settings)?;
    let particles = soft.particle_count();
    let soft_id = soft.id;
    physics
        .get_mut(body_id)
        .ok_or_else(|| format!("wheel carrier '{}' disappeared", spec.body))?
        .collision_enabled = false;
    Ok((soft_id, particles))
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
    /// Optional presentation shape. Physics uses `shape`; this is useful for
    /// a soft wheel whose rigid carrier has an outer inertia shape but whose
    /// visible rim is smaller than the deformable tire.
    #[serde(default)]
    pub visual_shape: Option<ShapeSpec>,
    #[serde(default)]
    pub body: BodySpec,
    #[serde(default = "default_color")]
    pub color: [f32; 4],
}

impl SpawnCommand {
    pub(crate) fn render_shape(&self) -> Result<Shape, String> {
        self.visual_shape.as_ref().unwrap_or(&self.shape).to_shape()
    }
}

fn default_color() -> [f32; 4] {
    [0.25, 0.55, 0.95, 1.0]
}

/// Spawn a complete low-poly GLB as one automatically tessellated soft body.
/// `parts` optionally limits the imported node names; by default every
/// primitive is included so the visual and collision meshes stay aligned.
#[derive(Clone, Debug, Deserialize)]
pub struct SpawnModelCommand {
    pub id: String,
    pub model: String,
    #[serde(default)]
    pub body: BodySpec,
    #[serde(default)]
    pub variant: DeformationVariant,
    #[serde(default)]
    pub settings: DeformationSettings,
    #[serde(default)]
    pub parts: Option<Vec<String>>,
}

/// Connect an already spawned deformable tire model to a rigid cylinder
/// carrier. The carrier remains available to torque and revolute-joint
/// commands under `body`.
#[derive(Clone, Debug, Deserialize)]
pub struct AttachSoftWheelCommand {
    /// Existing spawn_model ID for the tire.
    pub id: String,
    /// Existing rigid spawn ID for the wheel carrier.
    pub body: String,
    #[serde(default)]
    pub settings: SoftWheelSettings,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CrushCommand {
    pub id: String,
    pub center: [f32; 3],
    pub radius: f32,
    pub displacement: [f32; 3],
    #[serde(default = "default_crush_strength")]
    pub strength: f32,
}

fn default_crush_strength() -> f32 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct ScaleDeformationCommand {
    pub id: String,
    pub center: [f32; 3],
    pub scale: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct DeformationBenchmarkCommand {
    pub model: String,
    pub count: usize,
    pub ticks: u32,
    #[serde(default)]
    pub variant: DeformationVariant,
    #[serde(default)]
    pub settings: DeformationSettings,
    #[serde(default = "default_benchmark_columns")]
    pub columns: usize,
    #[serde(default = "default_benchmark_spacing")]
    pub spacing: f32,
}

fn default_benchmark_columns() -> usize {
    4
}

fn default_benchmark_spacing() -> f32 {
    6.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct SoftWheelBenchmarkCommand {
    pub count: usize,
    pub ticks: u32,
    #[serde(default)]
    pub variant: DeformationVariant,
    #[serde(default)]
    pub settings: DeformationSettings,
    #[serde(default)]
    pub wheel_settings: SoftWheelSettings,
    #[serde(default = "default_benchmark_columns")]
    pub columns: usize,
    #[serde(default = "default_soft_wheel_benchmark_spacing")]
    pub spacing: f32,
    #[serde(default = "default_soft_wheel_radius")]
    pub radius: f32,
    #[serde(default = "default_soft_wheel_half_width")]
    pub half_width: f32,
    #[serde(default = "default_soft_wheel_mass")]
    pub mass: f32,
    #[serde(default = "default_soft_wheel_friction")]
    pub friction: f32,
}

fn default_soft_wheel_benchmark_spacing() -> f32 {
    3.0
}
fn default_soft_wheel_radius() -> f32 {
    0.5
}
fn default_soft_wheel_half_width() -> f32 {
    0.25
}
fn default_soft_wheel_mass() -> f32 {
    20.0
}
fn default_soft_wheel_friction() -> f32 {
    1.0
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
    #[serde(default = "default_collision_enabled")]
    pub collision_enabled: bool,
}

fn default_collision_enabled() -> bool {
    true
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
            collision_enabled: true,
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
        body.collision_enabled = spec.collision_enabled;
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
    pub model_names: HashMap<String, u64>,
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
            model_names: HashMap::new(),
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
    // Automation consumers need frame timestamps while the process is still
    // running, not only after stdout has been flushed at exit.
    let _ = std::io::stdout().flush();
}

pub fn snapshot_json(world: &World) -> Value {
    snapshot_json_impl(world, false)
}

pub(crate) fn snapshot_json_impl(world: &World, include_particles: bool) -> Value {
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
                "collision_enabled": body.collision_enabled,
            })
        })
        .collect::<Vec<_>>();
    let soft_bodies = world
        .soft_bodies()
        .map(|body| {
            // Snapshots are infrequent, but including small samples of both
            // meshes makes deformation regression tests meaningful without
            // serializing a dense vehicle. The physics mesh may be an LOD;
            // the render mesh always retains every source/UV vertex.
            let positions = body.render_positions();
            let collision = body.current_collision_mesh();
            let collision_positions = collision.vertices;
            let mut minimum = Vec3::splat(f32::INFINITY);
            let mut maximum = Vec3::splat(f32::NEG_INFINITY);
            for position in &positions {
                minimum = minimum.min(*position);
                maximum = maximum.max(*position);
            }
            let particle_positions = body.particle_positions();
            let particle_velocities = body.particle_velocities();
            let mut particle_minimum = Vec3::splat(f32::INFINITY);
            let mut particle_maximum = Vec3::splat(f32::NEG_INFINITY);
            let mut particle_center = Vec3::ZERO;
            for position in &particle_positions {
                particle_minimum = particle_minimum.min(*position);
                particle_maximum = particle_maximum.max(*position);
                particle_center += *position;
            }
            if !particle_positions.is_empty() {
                particle_center /= particle_positions.len() as f32;
            }
            let mut max_particle_speed = 0.0_f32;
            let mut speed_sum = 0.0_f32;
            let mut velocities_finite = true;
            for velocity in &particle_velocities {
                let speed = velocity.length();
                if !speed.is_finite() {
                    velocities_finite = false;
                    max_particle_speed = f32::INFINITY;
                    break;
                }
                max_particle_speed = max_particle_speed.max(speed);
                speed_sum += speed;
            }
            let mean_particle_speed = if velocities_finite && !particle_velocities.is_empty() {
                speed_sum / particle_velocities.len() as f32
            } else if velocities_finite {
                0.0
            } else {
                f32::INFINITY
            };
            let min_vertex = positions
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.y.total_cmp(&b.y)
                })
                .map(|(index, _)| index)
                .unwrap_or(0);
            let sample_count = if collision_positions.len() <= 64 {
                collision_positions.len()
            } else {
                16
            };
            let collision_vertices = collision_positions[..sample_count]
                .iter()
                .map(|position| vec_array(*position))
                .collect::<Vec<_>>();
            let mut body_json = json!({
                "id": body.name,
                "soft_body_id": body.id.get(),
                "variant": body.variant,
                "settings": body.settings,
                "wheel": body.wheel_attachment().map(|wheel| json!({
                    "body_id": wheel.body_id.get(),
                    "radius": wheel.radius,
                    "half_width": wheel.half_width,
                    "rim_radius": wheel.rim_radius,
                    "settings": wheel.settings,
                })),
                "gravity_scale": body.gravity_scale,
                "static": body.is_static,
                "particle_count": body.particle_count(),
                "particle_finite": particle_positions.iter().all(|position| position.is_finite()),
                "constraints": {
                    "distance": body.constraint_counts().0,
                    "tetrahedra": body.constraint_counts().1,
                    "clusters": body.constraint_counts().2,
                },
                "mass": body.total_mass(),
                "max_displacement": body.max_displacement(),
                "current_aabb": {"min": vec_array(minimum), "max": vec_array(maximum)},
                "particle_aabb": {"min": vec_array(particle_minimum), "max": vec_array(particle_maximum)},
                "particle_center": vec_array(particle_center),
                "particle_velocity_finite": velocities_finite,
                "max_particle_speed": max_particle_speed,
                "mean_particle_speed": mean_particle_speed,
                "max_binding_offset": body.max_binding_offset(),
                "min_vertex": min_vertex,
                "min_vertex_offset": body.binding_offset(min_vertex).map(vec_array),
                "render_mesh": {
                    "vertex_count": positions.len(),
                    "triangle_count": body.source_mesh().triangles.len(),
                    "finite": positions.iter().all(|position| position.is_finite()),
                },
                "collision_mesh": {
                    "vertex_count": collision_positions.len(),
                    "triangle_count": collision.triangles.len(),
                    "vertices_sample": collision_vertices,
                    "finite": collision_positions.iter().all(|position| position.is_finite()),
                },
            });
            if include_particles {
                body_json["particle_positions"] = json!(particle_positions
                    .iter()
                    .map(|position| vec_array(*position))
                    .collect::<Vec<_>>());
            }
            body_json
        })
        .collect::<Vec<_>>();
    json!({
        "scenario": "physics",
        "tick": world.tick,
        "body_count": world.physical_len(),
        "rigid_body_count": world.rigid_len(),
        "soft_body_count": world.soft_len(),
        "soft_wheel_count": world.soft_bodies().filter(|body| body.is_wheel_attached()).count(),
        "broad_phase_candidate_pairs": world.broad_phase_candidate_pairs,
        "soft_body_contacts": world.soft_body_contacts,
        "gravity": vec_array(world.gravity),
        "bodies": bodies,
        "soft_bodies": soft_bodies,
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
            .add_message::<SpawnModelVisual>()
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
    mut model_spawn_events: MessageWriter<SpawnModelVisual>,
    mut camera_events: MessageWriter<CameraTransform>,
    mut actions: MessageWriter<AppAction>,
    mut model_assets: ResMut<ModelAssets>,
    mut model_instances: ResMut<ModelInstances>,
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
                if harness.names.contains_key(&spec.id)
                    || harness.model_names.contains_key(&spec.id)
                {
                    return Err(format!("duplicate body id '{}'", spec.id));
                }
                let body = spec.build_body()?;
                let render_shape = spec.render_shape()?;
                let color = spec.color;
                let name = spec.id.clone();
                let body_id = physics.spawn(body)?;
                harness.names.insert(name.clone(), body_id);
                spawn_events.write(SpawnVisual {
                    body_id,
                    shape: render_shape,
                    color,
                });
                emit(json!({
                    "type": "spawned",
                    "id": name,
                    "body_id": body_id.get(),
                }));
            }
            HarnessCommand::SpawnModel(spec) => {
                spawn_model_command(
                    &spec,
                    &mut harness,
                    &mut physics,
                    &mut model_assets,
                    &mut model_instances,
                    &mut model_spawn_events,
                )?;
            }
            HarnessCommand::AttachSoftWheel(spec) => {
                let (soft_id, particles) =
                    attach_soft_wheel_command(&spec, &harness.names, &mut physics)?;
                emit(json!({
                    "type": "soft_wheel_attached",
                    "id": spec.id,
                    "body": spec.body,
                    "soft_body_id": soft_id.get(),
                    "particles": particles,
                }));
            }
            HarnessCommand::Crush(spec) => {
                let body = physics
                    .soft_body_named_mut(&spec.id)
                    .ok_or_else(|| format!("unknown deformable model '{}'", spec.id))?;
                body.apply_radial_displacement(
                    Vec3::from(spec.center),
                    spec.radius,
                    Vec3::from(spec.displacement),
                    spec.strength,
                );
                emit(json!({
                    "type": "deformation_applied",
                    "id": spec.id,
                    "max_displacement": body.max_displacement(),
                }));
            }
            HarnessCommand::ScaleDeformation(spec) => {
                let body = physics
                    .soft_body_named_mut(&spec.id)
                    .ok_or_else(|| format!("unknown deformable model '{}'", spec.id))?;
                body.apply_affine_scale(Vec3::from(spec.center), Vec3::from(spec.scale));
                emit(json!({
                    "type": "deformation_scaled",
                    "id": spec.id,
                    "max_displacement": body.max_displacement(),
                }));
            }
            HarnessCommand::ResetDeformation { id } => {
                let body = physics
                    .soft_body_named_mut(&id)
                    .ok_or_else(|| format!("unknown deformable model '{id}'"))?;
                body.reset();
                emit(json!({"type": "deformation_reset", "id": id}));
            }
            HarnessCommand::SetDeformationDamping { id, damping } => {
                if !damping.is_finite() || damping < 0.0 {
                    return Err("deformation damping must be finite and non-negative".into());
                }
                let body = physics
                    .soft_body_named_mut(&id)
                    .ok_or_else(|| format!("unknown deformable model '{id}'"))?;
                body.settings.damping = damping;
                emit(json!({
                    "type": "deformation_damping_set",
                    "id": id,
                    "damping": damping,
                }));
            }
            HarnessCommand::BenchmarkDeformation(spec) => {
                benchmark_deformation_command(
                    &spec,
                    &mut harness,
                    &mut physics,
                    &mut model_assets,
                    &mut model_instances,
                    &mut model_spawn_events,
                )?;
            }
            HarnessCommand::BenchmarkSoftWheel(spec) => {
                benchmark_soft_wheel_command(
                    &spec,
                    &mut harness,
                    &mut physics,
                    &mut model_assets,
                    &mut model_instances,
                    &mut model_spawn_events,
                )?;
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
            HarnessCommand::Snapshot {
                path,
                include_particles,
            } => {
                let snapshot = snapshot_json_impl(&physics.0, include_particles);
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
            HarnessCommand::FollowCamera(spec) => {
                let body_id = resolve_body_id(&harness.names, &spec.body)?;
                let body = physics
                    .get(body_id)
                    .ok_or_else(|| format!("unknown camera body '{}'", spec.body))?;
                let position = body.position + Vec3::from(spec.offset);
                let target = body.position + Vec3::from(spec.target_offset);
                if !position.is_finite() || !target.is_finite() {
                    return Err("follow camera position and target must be finite".into());
                }
                let pose = CameraPose {
                    position: position.to_array(),
                    target: target.to_array(),
                };
                camera_events.write(CameraTransform { pose });
                emit(json!({
                    "type": "camera_followed",
                    "body": spec.body,
                    "position": position.to_array(),
                    "target": target.to_array(),
                }));
            }
            HarnessCommand::Clear => {
                physics.clear();
                harness.names.clear();
                harness.model_names.clear();
                model_instances.clear();
                harness.skip_playback = true;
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

fn benchmark_deformation_command(
    spec: &DeformationBenchmarkCommand,
    harness: &mut Harness,
    physics: &mut PhysicsWorld,
    model_assets: &mut ModelAssets,
    model_instances: &mut ModelInstances,
    events: &mut MessageWriter<SpawnModelVisual>,
) -> Result<(), String> {
    if spec.count == 0 || spec.count > 256 {
        return Err("deformation benchmark count must be in 1..=256".into());
    }
    if spec.ticks == 0 || !spec.spacing.is_finite() || spec.spacing <= 0.0 {
        return Err("deformation benchmark needs ticks and a positive grid spacing".into());
    }
    if physics.soft_len() != 0 || !harness.model_names.is_empty() {
        return Err(
            "deformation benchmark requires no existing soft models; issue clear first".into(),
        );
    }
    spec.settings.validate()?;
    let columns = spec.columns.max(1);
    let rows = spec.count.div_ceil(columns);
    let spawn_start = Instant::now();
    for index in 0..spec.count {
        let column = index % columns;
        let row = index / columns;
        let x = (column as f32 - (columns - 1) as f32 * 0.5) * spec.spacing;
        let z = (row as f32 - (rows - 1) as f32 * 0.5) * spec.spacing;
        let spawn = SpawnModelCommand {
            id: format!("benchmark-{}-{index}", spec.model),
            model: spec.model.clone(),
            body: BodySpec {
                // Keep the benchmark bodies at their authored positions while
                // still exercising the complete dynamic soft-body solver.
                is_static: false,
                gravity_scale: 0.0,
                position: [x, 0.0, z],
                ..BodySpec::default()
            },
            variant: spec.variant,
            settings: spec.settings,
            parts: None,
        };
        spawn_model_command(
            &spawn,
            harness,
            physics,
            model_assets,
            model_instances,
            events,
        )?;
    }
    let spawn_elapsed = spawn_start.elapsed();
    let mut maximum_step = Duration::ZERO;
    let step_start = Instant::now();
    for _ in 0..spec.ticks {
        let one_step = Instant::now();
        physics.step(harness.fixed_dt);
        maximum_step = maximum_step.max(one_step.elapsed());
    }
    let step_elapsed = step_start.elapsed();
    let particles = physics
        .soft_bodies()
        .map(|body| body.particle_count())
        .sum::<usize>();
    let vertices = physics
        .soft_bodies()
        .map(|body| body.source_mesh().vertices.len())
        .sum::<usize>();
    let collision_vertices = physics
        .soft_bodies()
        .map(|body| body.collision_rest_mesh().vertices.len())
        .sum::<usize>();
    let finite = physics.soft_bodies().all(|body| {
        body.particle_positions()
            .iter()
            .all(|position| position.is_finite())
            && body
                .render_positions()
                .iter()
                .all(|position| position.is_finite())
            && body
                .current_collision_mesh()
                .vertices
                .iter()
                .all(|position| position.is_finite())
    });
    let steps = spec.ticks.max(1) as f64;
    emit(json!({
        "type": "deformation_benchmark_complete",
        "model": spec.model,
        "variant": spec.variant,
        "count": spec.count,
        "ticks": spec.ticks,
        "particles": particles,
        "source_vertices": vertices,
        "collision_vertices": collision_vertices,
        "spawn_ms": spawn_elapsed.as_secs_f64() * 1000.0,
        "step_ms": step_elapsed.as_secs_f64() * 1000.0 / steps,
        "max_step_ms": maximum_step.as_secs_f64() * 1000.0,
        "finite": finite,
    }));
    if !finite {
        return Err("deformation benchmark produced a non-finite state".into());
    }
    Ok(())
}

fn benchmark_soft_wheel_command(
    spec: &SoftWheelBenchmarkCommand,
    harness: &mut Harness,
    physics: &mut PhysicsWorld,
    model_assets: &mut ModelAssets,
    model_instances: &mut ModelInstances,
    events: &mut MessageWriter<SpawnModelVisual>,
) -> Result<(), String> {
    if spec.count == 0 || spec.count > 256 {
        return Err("soft wheel benchmark count must be in 1..=256".into());
    }
    if spec.ticks == 0
        || !spec.spacing.is_finite()
        || spec.spacing <= 0.0
        || !spec.radius.is_finite()
        || spec.radius <= 0.0
        || !spec.half_width.is_finite()
        || spec.half_width <= 0.0
        || !spec.mass.is_finite()
        || spec.mass <= 0.0
        || !spec.friction.is_finite()
        || spec.friction < 0.0
    {
        return Err("soft wheel benchmark has invalid timing, geometry, mass, or friction".into());
    }
    spec.settings.validate()?;
    spec.wheel_settings.validate()?;
    if physics.physical_len() != 0 || !harness.names.is_empty() || !harness.model_names.is_empty() {
        return Err("soft wheel benchmark requires a cleared world".into());
    }
    let columns = spec.columns.max(1);
    let rows = spec.count.div_ceil(columns);
    let rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let floor = Body::static_body(
        "benchmark-floor",
        Shape::Box {
            half_extents: Vec3::new(1000.0, 0.5, 1000.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )?;
    let floor_id = physics.spawn(floor)?;
    harness.names.insert("benchmark-floor".into(), floor_id);

    let spawn_start = Instant::now();
    for index in 0..spec.count {
        let column = index % columns;
        let row = index / columns;
        let x = (column as f32 - (columns - 1) as f32 * 0.5) * spec.spacing;
        let z = (row as f32 - (rows - 1) as f32 * 0.5) * spec.spacing;
        let position = Vec3::new(x, spec.radius + 0.01, z);
        let core_name = format!("benchmark-core-{index}");
        let mut core = Body::new(
            &core_name,
            Shape::Cylinder {
                radius: spec.radius,
                half_height: spec.half_width,
            },
            position,
            rotation,
            spec.mass,
        )?;
        core.friction = spec.friction;
        core.collision_enabled = false;
        let core_id = physics.spawn(core)?;
        harness.names.insert(core_name, core_id);
        let tire_name = format!("benchmark-tire-{index}");
        let spawn = SpawnModelCommand {
            id: tire_name.clone(),
            model: "soft_wheel".into(),
            body: BodySpec {
                mass: spec.mass,
                position: position.to_array(),
                rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
                ..BodySpec::default()
            },
            variant: spec.variant,
            settings: spec.settings,
            parts: None,
        };
        spawn_model_command_with_names(
            &spawn,
            &mut harness.model_names,
            &harness.names,
            physics,
            model_assets,
            model_instances,
            events,
        )?;
        let attach = AttachSoftWheelCommand {
            id: tire_name,
            body: format!("benchmark-core-{index}"),
            settings: spec.wheel_settings,
        };
        attach_soft_wheel_command(&attach, &harness.names, physics)?;
    }
    let spawn_elapsed = spawn_start.elapsed();
    let mut maximum_step = Duration::ZERO;
    let mut step_times = Vec::with_capacity(spec.ticks as usize);
    let step_start = Instant::now();
    for _ in 0..spec.ticks {
        let one_step = Instant::now();
        physics.step(harness.fixed_dt);
        let elapsed = one_step.elapsed();
        maximum_step = maximum_step.max(elapsed);
        step_times.push(elapsed);
    }
    let step_elapsed = step_start.elapsed();
    let particles = physics
        .soft_bodies()
        .map(|body| body.particle_count())
        .sum::<usize>();
    let finite = physics.bodies().all(|body| {
        body.position.is_finite()
            && body.rotation.is_finite()
            && body.linear_velocity.is_finite()
            && body.angular_velocity.is_finite()
    }) && physics.soft_bodies().all(|body| {
        body.particle_positions().iter().all(|p| p.is_finite())
            && body.render_positions().iter().all(|p| p.is_finite())
    });
    let steps = spec.ticks.max(1) as f64;
    step_times.sort();
    let percentile_ms = |fraction: f64| {
        if step_times.is_empty() {
            0.0
        } else {
            let index = ((step_times.len() - 1) as f64 * fraction).round() as usize;
            step_times[index].as_secs_f64() * 1000.0
        }
    };
    emit(json!({
        "type": "soft_wheel_benchmark_complete",
        "variant": spec.variant,
        "count": spec.count,
        "ticks": spec.ticks,
        "particles": particles,
        "spawn_ms": spawn_elapsed.as_secs_f64() * 1000.0,
        "step_ms": step_elapsed.as_secs_f64() * 1000.0 / steps,
        "median_step_ms": percentile_ms(0.5),
        "p95_step_ms": percentile_ms(0.95),
        "max_step_ms": maximum_step.as_secs_f64() * 1000.0,
        "finite": finite,
    }));
    if !finite {
        return Err("soft wheel benchmark produced a non-finite state".into());
    }
    Ok(())
}

fn spawn_model_command(
    spec: &SpawnModelCommand,
    harness: &mut Harness,
    physics: &mut PhysicsWorld,
    model_assets: &mut ModelAssets,
    model_instances: &mut ModelInstances,
    events: &mut MessageWriter<SpawnModelVisual>,
) -> Result<(), String> {
    spawn_model_command_with_names(
        spec,
        &mut harness.model_names,
        &harness.names,
        physics,
        model_assets,
        model_instances,
        events,
    )
}

pub(crate) fn spawn_model_command_with_names(
    spec: &SpawnModelCommand,
    model_names: &mut HashMap<String, u64>,
    rigid_names: &HashMap<String, BodyId>,
    physics: &mut PhysicsWorld,
    model_assets: &mut ModelAssets,
    model_instances: &mut ModelInstances,
    events: &mut MessageWriter<SpawnModelVisual>,
) -> Result<(), String> {
    if model_names.contains_key(&spec.id) || rigid_names.contains_key(&spec.id) {
        return Err(format!("duplicate model id '{}'", spec.id));
    }
    let position = Vec3::from(spec.body.position);
    let rotation = Quat::from_xyzw(
        spec.body.rotation[0],
        spec.body.rotation[1],
        spec.body.rotation[2],
        spec.body.rotation[3],
    );
    let rotation_length_squared = rotation.length_squared();
    if !position.is_finite()
        || !rotation.is_finite()
        || !rotation_length_squared.is_finite()
        || rotation_length_squared <= f32::EPSILON
    {
        return Err(format!("model '{}' has an invalid transform", spec.id));
    }
    let rotation = rotation.normalize();
    if !rotation.is_finite() {
        return Err(format!("model '{}' has an invalid transform", spec.id));
    }
    spec.settings.validate()?;
    if !spec.body.linear_velocity.iter().all(|v| v.is_finite())
        || !spec.body.angular_velocity.iter().all(|v| v.is_finite())
        || !spec.body.gravity_scale.is_finite()
    {
        return Err(format!("model '{}' has invalid motion properties", spec.id));
    }
    if !spec.body.is_static && (!spec.body.mass.is_finite() || spec.body.mass <= 0.0) {
        return Err(format!("model '{}' mass must be positive", spec.id));
    }
    // These fields belong to the rigid Body API. Silently accepting them for
    // a soft model would produce a misleading scenario, so reject them until
    // the soft-body adapter implements their semantics explicitly.
    if Vec3::from(spec.body.angular_velocity) != Vec3::ZERO
        || spec.body.friction != 0.5
        || spec.body.restitution != 0.0
        || spec.body.linear_damping != 0.0
        || spec.body.angular_damping != 0.0
    {
        return Err(format!(
            "model '{}' uses unsupported rigid-only motion properties; use static, mass, position, rotation, linear_velocity, and gravity_scale",
            spec.id
        ));
    }

    // Borrow the cached asset: images are Arc-backed and mesh data is only
    // read while assembling the simulation's root-local coordinate space.
    let asset = model_assets.0.load(&spec.model)?;
    let selected = asset
        .parts
        .iter()
        .enumerate()
        .filter(|(_, part)| {
            spec.parts.as_ref().is_none_or(|names| {
                names
                    .iter()
                    .any(|name| name == "*" || name == &part.node_name || name == &part.role)
            })
        })
        .collect::<Vec<_>>();
    if selected.is_empty() {
        return Err(format!("model '{}' has no selected mesh parts", spec.id));
    }

    let mut combined = MeshData {
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let mut visual_parts = Vec::with_capacity(selected.len());
    for (part_index, part) in selected {
        let offset = combined.vertices.len();
        let offset_u32 = u32::try_from(offset)
            .map_err(|_| format!("model '{}' has too many vertices", spec.id))?;
        combined.vertices.extend(part.mesh.vertices.iter().copied());
        combined
            .triangles
            .extend(part.mesh.triangles.iter().map(|triangle| {
                [
                    triangle[0] + offset_u32,
                    triangle[1] + offset_u32,
                    triangle[2] + offset_u32,
                ]
            }));
        visual_parts.push(ModelPartVisualSpawn {
            part_index,
            vertex_offset: offset,
            vertex_count: part.mesh.vertices.len(),
        });
    }
    combined.validate()?;
    let template_key = format!(
        "{}|{:?}|{}|{}|{}",
        spec.model,
        spec.parts,
        spec.settings.target_spacing.to_bits(),
        spec.settings.max_particles,
        spec.settings.collision_vertex_limit
    );
    if !model_assets.1.templates.contains_key(&template_key) {
        let prototype = SoftBody::from_mesh(
            spec.id.clone(),
            combined,
            Vec3::ZERO,
            Quat::IDENTITY,
            spec.settings,
        )?;
        model_assets
            .1
            .templates
            .insert(template_key.clone(), prototype);
    }
    let prototype = model_assets
        .1
        .templates
        .get(&template_key)
        .ok_or_else(|| "deformation template was not cached".to_string())?;
    let mut soft = prototype.clone_with_transform(spec.id.clone(), position, rotation);
    soft.settings = spec.settings;
    soft.set_variant(spec.variant);
    soft.set_mass(spec.body.mass)?;
    soft.set_static(spec.body.is_static);
    soft.set_linear_velocity(if spec.body.is_static {
        Vec3::ZERO
    } else {
        Vec3::from(spec.body.linear_velocity)
    })?;
    soft.set_gravity_scale(if spec.body.is_static {
        0.0
    } else {
        spec.body.gravity_scale
    })?;
    if soft
        .particle_positions()
        .iter()
        .any(|position| !position.is_finite())
        || soft
            .render_positions()
            .iter()
            .any(|position| !position.is_finite())
    {
        return Err(format!(
            "model '{}' transform produces a non-finite soft-body state",
            spec.id
        ));
    }
    let soft_id = physics.spawn_soft_body(soft)?;
    let instance_id = model_instances.insert(spec.model.clone(), soft_id, spec.id.clone());
    model_names.insert(spec.id.clone(), instance_id);
    events.write(SpawnModelVisual {
        instance_id,
        model: spec.model.clone(),
        soft_body: soft_id,
        parts: visual_parts.clone(),
    });
    let body = physics
        .get_soft(soft_id)
        .ok_or_else(|| "new soft body disappeared during spawn".to_string())?;
    emit(json!({
        "type": "model_spawned",
        "id": spec.id,
        "model": spec.model,
        "instance_id": instance_id,
        "soft_body_id": soft_id.get(),
        "variant": spec.variant,
        "particles": body.particle_count(),
        "parts": visual_parts.len(),
    }));
    Ok(())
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

    #[test]
    fn scenario_deserializes_post_impact_damping_and_dense_snapshots() {
        let scenario: Scenario = serde_json::from_str(
            r#"{
                "commands": [
                    {"type": "set_deformation_damping", "id": "car", "damping": 20.0},
                    {"type": "snapshot", "path": "state.json", "include_particles": true}
                ]
            }"#,
        )
        .unwrap();
        assert!(matches!(
            &scenario.commands[0],
            HarnessCommand::SetDeformationDamping { id, damping }
                if id == "car" && *damping == 20.0
        ));
        assert!(matches!(
            &scenario.commands[1],
            HarnessCommand::Snapshot {
                include_particles,
                ..
            } if *include_particles
        ));
    }
}
