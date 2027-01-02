use std::{
    collections::{HashMap, VecDeque},
    fs,
    time::{Duration, Instant},
};

use bevy::{
    ecs::observer::On,
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::{Activate, Button},
};
use racetral_physics::{BodyId, Vec3};
use serde_json::json;

use crate::{
    action::AppAction,
    harness::{
        Harness, HarnessCommand, Scenario, SpawnCommand, apply_step_torques,
        attach_soft_wheel_command, emit, run_harness, snapshot_json_impl,
        spawn_model_command_with_names,
    },
    model_rendering::SpawnModelVisual,
    physics::{ModelAssets, ModelInstances, PhysicsWorld},
    rendering::{CameraPose, CameraTransform, OffscreenTarget, RenderConfig, SpawnVisual},
    test_defs,
};

const BACKGROUND: Color = Color::srgb(0.035, 0.045, 0.065);
const BUTTON: Color = Color::srgb(0.12, 0.17, 0.24);
const BUTTON_HOVER: Color = Color::srgb(0.18, 0.28, 0.38);
const BUTTON_PRESSED: Color = Color::srgb(0.25, 0.48, 0.58);
const TEXT: Color = Color::srgb(0.91, 0.95, 1.0);
const MUTED_TEXT: Color = Color::srgb(0.62, 0.72, 0.82);
const ACCENT: Color = Color::srgb(0.25, 0.8, 0.9);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    MainMenu,
    Tests,
    Running,
}

impl Screen {
    fn as_str(self) -> &'static str {
        match self {
            Self::MainMenu => "main_menu",
            Self::Tests => "tests",
            Self::Running => "running",
        }
    }
}

#[derive(Resource)]
pub struct UiState {
    /// `None` hides the UI for legacy physics-only scenario runs.
    pub screen: Option<Screen>,
    pub selected_test: Option<String>,
    pub notice: Option<String>,
    pub dirty: bool,
}

impl UiState {
    pub fn new(screen: Option<Screen>) -> Self {
        Self {
            screen,
            selected_test: None,
            notice: None,
            dirty: true,
        }
    }

    fn show(&mut self, screen: Screen) {
        self.screen = Some(screen);
        self.notice = None;
        self.dirty = true;
        emit(json!({"type": "screen", "screen": screen.as_str()}));
    }
}

impl Default for UiState {
    fn default() -> Self {
        Self::new(Some(Screen::MainMenu))
    }
}

#[derive(Clone, Debug)]
pub struct PhysicsTest {
    pub id: String,
    pub name: String,
    pub description: String,
    pub scenario: Scenario,
    /// Measure physics-only step timings and emit a benchmark summary.
    pub benchmark: bool,
}

#[derive(Resource)]
pub struct PhysicsTestRegistry {
    pub tests: Vec<PhysicsTest>,
}

impl PhysicsTestRegistry {
    pub fn load() -> Result<Self, String> {
        let definitions = [
            (
                "sphere-drop",
                "Sphere drop",
                "A sphere falls onto a static floor and settles.",
                include_str!("../scenarios/tests/sphere_drop.json"),
            ),
            (
                "box-stack",
                "Box stack",
                "Stacked boxes demonstrate stable face contacts.",
                include_str!("../scenarios/tests/box_stack.json"),
            ),
            (
                "cylinder-rolling",
                "Cylinder rolling",
                "Compare high- and low-friction spinning cylinders.",
                include_str!("../scenarios/tests/cylinder_rolling.json"),
            ),
            (
                "soft-cylinder-rolling",
                "Soft cylinder rolling",
                "A deformable tire carrier drops onto a floor and rolls.",
                include_str!("../scenarios/tests/soft_wheel_rolling.json"),
            ),
            (
                "soft-car",
                "Soft car rear-wheel drive",
                "Four deformable tires support rear-torque and chassis joints.",
                include_str!("../scenarios/tests/soft_car.json"),
            ),
            (
                "soft-dragster",
                "Soft dragster wheelspin",
                "A soft tire survives huge torque on a slippery surface.",
                include_str!("../scenarios/tests/soft_dragster.json"),
            ),
            (
                "soft-heavy",
                "Soft super-heavy vehicle",
                "Half-compressed soft tires still drive a very heavy chassis.",
                include_str!("../scenarios/tests/soft_heavy.json"),
            ),
        ];
        let mut tests = Vec::with_capacity(definitions.len());
        for (id, name, description, source) in definitions {
            let scenario: Scenario = serde_json::from_str(source)
                .map_err(|error| format!("invalid built-in test '{id}': {error}"))?;
            scenario
                .gravity_vector()
                .map_err(|error| format!("invalid built-in test '{id}': {error}"))?;
            tests.push(PhysicsTest {
                id: id.to_string(),
                name: name.to_string(),
                description: description.to_string(),
                scenario,
                benchmark: false,
            });
        }
        tests.push(PhysicsTest {
            id: "cube-benchmark".to_string(),
            name: "Cube benchmark".to_string(),
            description: "1,000 cubes: a 60-step broad-phase and contact benchmark.".to_string(),
            scenario: test_defs::cube_benchmark_scenario(),
            benchmark: true,
        });
        tests.push(PhysicsTest {
            id: "car".to_string(),
            name: "Car rear-wheel drive".to_string(),
            description: "Four-wheel rear-torque and joint stability test.".to_string(),
            scenario: test_defs::car_scenario(),
            benchmark: false,
        });
        tests.push(PhysicsTest {
            id: "deformation".to_string(),
            name: "Deformation solver comparison".to_string(),
            description: "VBD mesh, particle XPBD, and shape matching on the coupe.".to_string(),
            scenario: test_defs::deformation_scenario(),
            benchmark: false,
        });
        Ok(Self { tests })
    }

    pub fn get(&self, id: &str) -> Option<&PhysicsTest> {
        self.tests.iter().find(|test| test.id == id)
    }
}

impl FromWorld for PhysicsTestRegistry {
    fn from_world(_world: &mut World) -> Self {
        Self::load().unwrap_or_else(|error| panic!("could not load physics tests: {error}"))
    }
}

#[derive(Resource, Default)]
pub struct TestPlayer {
    pub current: Option<PhysicsTest>,
    pub commands: VecDeque<HarnessCommand>,
    pub names: HashMap<String, BodyId>,
    pub fixed_dt: f32,
    pub paused: bool,
    pub completed: bool,
    pub benchmark_elapsed: Duration,
    pub benchmark_steps: u64,
    accumulator: f32,
}

impl TestPlayer {
    fn start(&mut self, test: PhysicsTest) -> Result<(), String> {
        test.scenario.gravity_vector()?;
        self.fixed_dt = 1.0 / test.scenario.tick_rate;
        self.commands = test.scenario.commands.clone().into();
        self.names.clear();
        self.paused = false;
        self.completed = false;
        self.benchmark_elapsed = Duration::ZERO;
        self.benchmark_steps = 0;
        self.accumulator = 0.0;
        self.current = Some(test);
        Ok(())
    }

    fn stop(&mut self) {
        self.current = None;
        self.commands.clear();
        self.names.clear();
        self.paused = false;
        self.completed = false;
        self.benchmark_elapsed = Duration::ZERO;
        self.benchmark_steps = 0;
        self.accumulator = 0.0;
    }
}

#[derive(Component)]
struct UiRoot;

#[derive(Component)]
struct UiButton {
    id: String,
    action: AppAction,
}

#[derive(Component)]
struct PlaybackTickLabel;

pub struct AppPlugin {
    /// UI systems need asset, text, picking, and render plugins. Logic-only
    /// headless runs disable them while retaining navigation and playback.
    pub ui_enabled: bool,
}

impl Plugin for AppPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiState>()
            .init_resource::<TestPlayer>()
            .init_resource::<PhysicsTestRegistry>()
            .add_message::<AppAction>()
            .add_observer(button_activated)
            .add_systems(Update, apply_app_actions.after(run_harness))
            .add_systems(Update, advance_test.after(apply_app_actions));

        if self.ui_enabled {
            app.add_systems(
                Update,
                (
                    sync_ui.after(advance_test),
                    update_playback_labels.after(sync_ui),
                    keyboard_actions,
                    update_button_appearance,
                ),
            );
        }
    }
}

fn button_activated(
    event: On<Activate>,
    buttons: Query<&UiButton>,
    mut actions: MessageWriter<AppAction>,
) {
    if let Ok(button) = buttons.get(event.entity) {
        actions.write(button.action.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_app_actions(
    mut actions: MessageReader<AppAction>,
    mut ui: ResMut<UiState>,
    mut player: ResMut<TestPlayer>,
    mut harness: ResMut<Harness>,
    mut physics: ResMut<PhysicsWorld>,
    mut model_instances: ResMut<ModelInstances>,
    registry: Res<PhysicsTestRegistry>,
    buttons: Query<&UiButton>,
    mut camera_events: MessageWriter<CameraTransform>,
) {
    // Include actions enqueued by `activate` in this pass. This keeps a
    // headless activate -> wait_for_test sequence synchronous and deterministic.
    let mut pending: VecDeque<AppAction> = actions.read().cloned().collect();
    while let Some(action) = pending.pop_front() {
        let result: Result<(), String> = (|| {
            match action {
                AppAction::ShowMainMenu => {
                    clear_scene(
                        &mut player,
                        &mut harness,
                        &mut physics,
                        &mut model_instances,
                    );
                    ui.show(Screen::MainMenu);
                }
                AppAction::ShowTests | AppAction::Back => {
                    clear_scene(
                        &mut player,
                        &mut harness,
                        &mut physics,
                        &mut model_instances,
                    );
                    ui.show(Screen::Tests);
                }
                AppAction::SelectTest(id) => {
                    let test = registry
                        .get(&id)
                        .ok_or_else(|| format!("unknown physics test '{id}'"))?;
                    ui.selected_test = Some(test.id.clone());
                    ui.notice = Some(test.description.clone());
                    ui.dirty = true;
                }
                AppAction::RunTest(id) => {
                    let test = registry
                        .get(&id)
                        .ok_or_else(|| format!("unknown physics test '{id}'"))?
                        .clone();
                    begin_test(
                        test,
                        &mut ui,
                        &mut player,
                        &mut harness,
                        &mut physics,
                        &mut model_instances,
                        &mut camera_events,
                    )?;
                }
                AppAction::StartTest => {
                    let id = ui
                        .selected_test
                        .clone()
                        .or_else(|| player.current.as_ref().map(|test| test.id.clone()))
                        .ok_or_else(|| "no physics test selected".to_string())?;
                    let test = registry
                        .get(&id)
                        .ok_or_else(|| format!("unknown physics test '{id}'"))?
                        .clone();
                    begin_test(
                        test,
                        &mut ui,
                        &mut player,
                        &mut harness,
                        &mut physics,
                        &mut model_instances,
                        &mut camera_events,
                    )?;
                }
                AppAction::Activate(id) => {
                    let action = buttons
                        .iter()
                        .find(|button| button.id.as_str() == id.as_str())
                        .map(|button| button.action.clone())
                        .or_else(|| fallback_button_action(&id, &registry))
                        .ok_or_else(|| format!("unknown UI button '{id}'"))?;
                    pending.push_back(action);
                }
                AppAction::Pause => {
                    if player.current.is_some() && !player.completed {
                        player.paused = true;
                        emit(json!({"type": "playback_paused"}));
                    }
                }
                AppAction::Resume => {
                    if player.current.is_some() && !player.completed {
                        player.paused = false;
                        player.accumulator = 0.0;
                        emit(json!({"type": "playback_resumed"}));
                    }
                }
                AppAction::TogglePause => {
                    if player.current.is_some() && !player.completed {
                        player.paused = !player.paused;
                        player.accumulator = 0.0;
                        emit(json!({
                            "type": if player.paused { "playback_paused" } else { "playback_resumed" }
                        }));
                    }
                }
                AppAction::Restart => {
                    let test = player
                        .current
                        .clone()
                        .or_else(|| {
                            ui.selected_test
                                .as_ref()
                                .and_then(|id| registry.get(id))
                                .cloned()
                        })
                        .ok_or_else(|| "no physics test selected to restart".to_string())?;
                    begin_test(
                        test,
                        &mut ui,
                        &mut player,
                        &mut harness,
                        &mut physics,
                        &mut model_instances,
                        &mut camera_events,
                    )?;
                }
                AppAction::Unavailable(message) => {
                    ui.notice = Some(message);
                    ui.dirty = true;
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            harness.fail(error);
            return;
        }
    }
}

fn fallback_button_action(id: &str, registry: &PhysicsTestRegistry) -> Option<AppAction> {
    match id {
        "free_play" => Some(AppAction::Unavailable(
            "Free play is not implemented yet.".to_string(),
        )),
        "sandbox" => Some(AppAction::Unavailable(
            "Sandbox is not implemented yet. Use Tests to explore physics.".to_string(),
        )),
        "tests" => Some(AppAction::ShowTests),
        "main_menu" | "menu" => Some(AppAction::ShowMainMenu),
        "test_list" => Some(AppAction::Back),
        "pause" => Some(AppAction::TogglePause),
        "restart" => Some(AppAction::Restart),
        _ => registry
            .get(id.strip_prefix("test:").unwrap_or(id))
            .map(|test| AppAction::RunTest(test.id.clone())),
    }
}

fn clear_scene(
    player: &mut TestPlayer,
    harness: &mut Harness,
    physics: &mut PhysicsWorld,
    model_instances: &mut ModelInstances,
) {
    player.stop();
    harness.playback_active = false;
    // Body IDs are reused after World::clear. Let the renderer remove old
    // visuals before new bodies with the same IDs are spawned.
    harness.skip_playback = true;
    harness.names.clear();
    harness.model_names.clear();
    model_instances.clear();
    physics.clear();
}

#[allow(clippy::too_many_arguments)]
fn begin_test(
    test: PhysicsTest,
    ui: &mut UiState,
    player: &mut TestPlayer,
    harness: &mut Harness,
    physics: &mut PhysicsWorld,
    model_instances: &mut ModelInstances,
    camera_events: &mut MessageWriter<CameraTransform>,
) -> Result<(), String> {
    let gravity = test.scenario.gravity_vector()?;
    clear_scene(player, harness, physics, model_instances);
    physics.gravity = gravity;
    player.start(test.clone())?;
    harness.fixed_dt = player.fixed_dt;
    harness.playback_active = true;
    harness.wait_for_commands = true;
    ui.selected_test = Some(test.id.clone());
    ui.show(Screen::Running);
    camera_events.write(CameraTransform {
        pose: test.scenario.camera,
    });
    emit(json!({"type": "test_started", "test": test.id}));
    Ok(())
}

/// Advance the active test through its ordinary scenario command list.
/// Immediate setup commands are coalesced; `step` commands are fixed-tick and
/// never depend on render frame rate in windowed mode.
#[allow(clippy::too_many_arguments)]
fn advance_test(
    mut player: ResMut<TestPlayer>,
    mut harness: ResMut<Harness>,
    mut physics: ResMut<PhysicsWorld>,
    mut model_instances: ResMut<ModelInstances>,
    mut model_assets: ResMut<ModelAssets>,
    time: Res<Time>,
    mut spawn_events: MessageWriter<SpawnVisual>,
    mut model_spawn_events: MessageWriter<SpawnModelVisual>,
    mut camera_events: MessageWriter<CameraTransform>,
) {
    if harness.done || harness.waiting_for_screenshot {
        return;
    }
    if harness.skip_playback {
        harness.skip_playback = false;
        return;
    }
    if player.current.is_none() || player.paused || player.completed {
        return;
    }

    if !harness.headless {
        player.accumulator += time.delta_secs().min(0.25);
    }

    let result: Result<(), String> = (|| {
        let mut steps_this_frame = 0_u32;
        loop {
            let Some(command) = player.commands.front().cloned() else {
                finish_test(&mut player, &mut harness, &physics)?;
                return Ok(());
            };

            match command {
                HarnessCommand::Spawn(spec) => {
                    spawn_test_body(&spec, &mut player, &mut physics, &mut spawn_events)?;
                    player.commands.pop_front();
                }
                HarnessCommand::SpawnModel(spec) => {
                    spawn_model_command_with_names(
                        &spec,
                        &mut harness.model_names,
                        &player.names,
                        &mut physics,
                        &mut model_assets,
                        &mut model_instances,
                        &mut model_spawn_events,
                    )?;
                    player.commands.pop_front();
                }
                HarnessCommand::AttachSoftWheel(spec) => {
                    let (soft_id, particles) =
                        attach_soft_wheel_command(&spec, &player.names, &mut physics)?;
                    player.commands.pop_front();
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
                    player.commands.pop_front();
                }
                HarnessCommand::ScaleDeformation(spec) => {
                    let body = physics
                        .soft_body_named_mut(&spec.id)
                        .ok_or_else(|| format!("unknown deformable model '{}'", spec.id))?;
                    body.apply_affine_scale(Vec3::from(spec.center), Vec3::from(spec.scale));
                    player.commands.pop_front();
                }
                HarnessCommand::ResetDeformation { id } => {
                    let body = physics
                        .soft_body_named_mut(&id)
                        .ok_or_else(|| format!("unknown deformable model '{id}'"))?;
                    body.reset();
                    player.commands.pop_front();
                }
                HarnessCommand::SetDeformationDamping { id, damping } => {
                    if !damping.is_finite() || damping < 0.0 {
                        return Err("deformation damping must be finite and non-negative".into());
                    }
                    let body = physics
                        .soft_body_named_mut(&id)
                        .ok_or_else(|| format!("unknown deformable model '{id}'"))?;
                    body.settings.damping = damping;
                    player.commands.pop_front();
                    emit(json!({
                        "type": "deformation_damping_set",
                        "id": id,
                        "damping": damping,
                    }));
                }
                HarnessCommand::SetCamera { position, target } => {
                    if !Vec3::from(position).is_finite() || !Vec3::from(target).is_finite() {
                        return Err("camera position and target must be finite".into());
                    }
                    camera_events.write(CameraTransform {
                        pose: CameraPose { position, target },
                    });
                    player.commands.pop_front();
                }
                HarnessCommand::FollowCamera(spec) => {
                    let body_id = player
                        .names
                        .get(&spec.body)
                        .copied()
                        .ok_or_else(|| format!("unknown camera body '{}'", spec.body))?;
                    let body = physics
                        .get(body_id)
                        .ok_or_else(|| format!("unknown camera body '{}'", spec.body))?;
                    let position = body.position + Vec3::from(spec.offset);
                    let target = body.position + Vec3::from(spec.target_offset);
                    if !position.is_finite() || !target.is_finite() {
                        return Err("follow camera position and target must be finite".into());
                    }
                    camera_events.write(CameraTransform {
                        pose: CameraPose {
                            position: position.to_array(),
                            target: target.to_array(),
                        },
                    });
                    player.commands.pop_front();
                    emit(json!({
                        "type": "camera_followed",
                        "body": spec.body,
                        "position": position.to_array(),
                        "target": target.to_array(),
                    }));
                }
                HarnessCommand::Snapshot {
                    path,
                    include_particles,
                } => {
                    write_test_snapshot(&player, &harness, &physics, path, include_particles)?;
                    player.commands.pop_front();
                }
                HarnessCommand::Clear => {
                    physics.clear();
                    player.names.clear();
                    harness.names.clear();
                    harness.model_names.clear();
                    model_instances.clear();
                    player.commands.pop_front();
                    // Do not spawn replacements until the next frame; the
                    // renderer needs a reconciliation pass for the clear.
                    emit(json!({"type": "cleared"}));
                    break;
                }
                HarnessCommand::AddRevoluteJoint(spec) => {
                    let joint = spec.add(&player.names, &mut physics)?;
                    player.commands.pop_front();
                    emit(json!({
                        "type": "joint_added",
                        "id": joint.get(),
                        "body_a": spec.body_a,
                        "body_b": spec.body_b,
                    }));
                }
                HarnessCommand::Step { ticks, torques } => {
                    if ticks == 0 {
                        player.commands.pop_front();
                        continue;
                    }
                    if !harness.headless && (player.accumulator + f32::EPSILON) < player.fixed_dt {
                        break;
                    }
                    if !harness.headless {
                        player.accumulator -= player.fixed_dt;
                    }
                    apply_step_torques(&torques, &player.names, &mut physics)?;
                    let benchmark = player.current.as_ref().is_some_and(|test| test.benchmark);
                    let step_start = benchmark.then(Instant::now);
                    physics.step(player.fixed_dt);
                    if let Some(start) = step_start {
                        player.benchmark_elapsed += start.elapsed();
                        player.benchmark_steps += 1;
                    }
                    steps_this_frame += 1;
                    if let Some(HarnessCommand::Step { ticks, .. }) = player.commands.front_mut() {
                        *ticks = ticks.saturating_sub(1);
                        if *ticks == 0 {
                            player.commands.pop_front();
                        }
                    }
                    if physics.tick.is_multiple_of(60) {
                        emit(json!({
                            "type": "playback_tick",
                            "test": player.current.as_ref().map(|test| test.id.clone()),
                            "tick": physics.tick,
                        }));
                    }
                    if harness.headless || steps_this_frame >= 8 {
                        if steps_this_frame >= 8 {
                            player.accumulator = 0.0;
                        }
                        break;
                    }
                }
                HarnessCommand::Quit => {
                    player.commands.pop_front();
                    finish_test(&mut player, &mut harness, &physics)?;
                    break;
                }
                HarnessCommand::Screenshot { .. } => {
                    return Err(
                        "screenshot commands belong in the headless automation scenario, not a test definition"
                            .into(),
                    );
                }
                _ => {
                    return Err(
                        "application commands are not valid inside a physics test definition"
                            .into(),
                    );
                }
            }
        }
        Ok(())
    })();

    if let Err(error) = result {
        harness.fail(error);
    }
}

fn finish_test(
    player: &mut TestPlayer,
    harness: &mut Harness,
    physics: &PhysicsWorld,
) -> Result<(), String> {
    player.completed = true;
    player.paused = true;
    harness.playback_active = false;
    let test_id = player.current.as_ref().map(|test| test.id.clone());
    emit(json!({
        "type": "test_completed",
        "test": test_id,
        "tick": physics.tick,
    }));

    if player.current.as_ref().is_some_and(|test| test.benchmark) {
        let steps = player.benchmark_steps;
        let elapsed_ms = player.benchmark_elapsed.as_secs_f64() * 1000.0;
        let ms_per_step = if steps > 0 {
            elapsed_ms / steps as f64
        } else {
            0.0
        };
        let finite = physics.bodies().all(|body| {
            body.position.is_finite()
                && body.rotation.is_finite()
                && body.linear_velocity.is_finite()
                && body.angular_velocity.is_finite()
        });
        emit(json!({
            "type": "benchmark_complete",
            "test": test_id,
            "steps": steps,
            "body_count": physics.len(),
            "elapsed_ms": elapsed_ms,
            "ms_per_step": ms_per_step,
            "broad_phase_candidate_pairs": physics.broad_phase_candidate_pairs,
            "finite": finite,
        }));
        if !finite {
            return Err("benchmark produced a non-finite body state".into());
        }
    }
    Ok(())
}

fn spawn_test_body(
    spec: &SpawnCommand,
    player: &mut TestPlayer,
    physics: &mut PhysicsWorld,
    spawn_events: &mut MessageWriter<SpawnVisual>,
) -> Result<(), String> {
    if player.names.contains_key(&spec.id) || physics.soft_body_named(&spec.id).is_some() {
        return Err(format!("duplicate body id '{}'", spec.id));
    }
    let body = spec.build_body()?;
    let render_shape = spec.render_shape()?;
    let color = spec.color;
    let name = spec.id.clone();
    let body_id = physics.spawn(body)?;
    player.names.insert(name.clone(), body_id);
    spawn_events.write(SpawnVisual {
        body_id,
        shape: render_shape,
        color,
    });
    if !player.current.as_ref().is_some_and(|test| test.benchmark) {
        emit(json!({
            "type": "spawned",
            "id": name,
            "body_id": body_id.get(),
        }));
    }
    Ok(())
}

fn write_test_snapshot(
    player: &TestPlayer,
    harness: &Harness,
    physics: &PhysicsWorld,
    path: Option<std::path::PathBuf>,
    include_particles: bool,
) -> Result<(), String> {
    let snapshot = snapshot_json_impl(&physics.0, include_particles);
    let path = path.map(|path| harness.resolve_path(&path));
    if let Some(path) = &path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create snapshot directory: {error}"))?;
        }
        let contents = serde_json::to_vec_pretty(&snapshot)
            .map_err(|error| format!("cannot encode snapshot: {error}"))?;
        fs::write(path, contents)
            .map_err(|error| format!("cannot write snapshot '{}': {error}", path.display()))?;
    }
    let mut event = json!({
        "type": "snapshot",
        "test": player.current.as_ref().map(|test| test.id.clone()),
        "state": snapshot,
    });
    if let Some(path) = path {
        event["path"] = json!(path);
    }
    emit(event);
    Ok(())
}

fn text_bundle(value: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(value),
        TextFont {
            font_size: FontSize::Px(size),
            ..default()
        },
        TextColor(color),
    )
}

fn button_bundle(
    id: impl Into<String>,
    label: impl Into<String>,
    action: AppAction,
) -> impl Bundle {
    sized_button_bundle(id, label, action, 430.0, 64.0, 25.0)
}

fn sized_button_bundle(
    id: impl Into<String>,
    label: impl Into<String>,
    action: AppAction,
    width: f32,
    height: f32,
    font_size: f32,
) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        UiButton {
            id: id.into(),
            action,
        },
        Node {
            width: px(width),
            height: px(height),
            margin: UiRect::all(px(7.0)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(px(1.0)),
            border_radius: BorderRadius::all(px(8.0)),
            ..default()
        },
        BackgroundColor(BUTTON),
        BorderColor::all(ACCENT),
        children![text_bundle(label, font_size, TEXT)],
    )
}

fn test_button_bundle(test: &PhysicsTest) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        UiButton {
            id: format!("test:{}", test.id),
            action: AppAction::RunTest(test.id.clone()),
        },
        Node {
            width: px(600.0),
            height: px(78.0),
            margin: UiRect::all(px(5.0)),
            flex_direction: FlexDirection::Column,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(px(1.0)),
            border_radius: BorderRadius::all(px(8.0)),
            ..default()
        },
        BackgroundColor(BUTTON),
        BorderColor::all(ACCENT),
        children![
            text_bundle(test.name.clone(), 22.0, TEXT),
            text_bundle(test.description.clone(), 16.0, MUTED_TEXT)
        ],
    )
}

fn sync_ui(
    mut commands: Commands,
    mut ui: ResMut<UiState>,
    roots: Query<Entity, With<UiRoot>>,
    registry: Res<PhysicsTestRegistry>,
    target: Option<Res<OffscreenTarget>>,
    config: Option<Res<RenderConfig>>,
) {
    if !ui.dirty {
        return;
    }
    for root in &roots {
        commands.entity(root).despawn();
    }
    ui.dirty = false;
    let Some(screen) = ui.screen else {
        return;
    };
    let selected_test = ui.selected_test.clone();
    let notice = ui.notice.clone();
    let camera = if config.is_some_and(|config| config.headless) {
        target.and_then(|target| target.camera)
    } else {
        None
    };

    let background = match screen {
        Screen::Running => Color::srgba(0.0, 0.0, 0.0, 0.08),
        _ => BACKGROUND,
    };
    let mut root = commands.spawn((
        UiRoot,
        Node {
            width: percent(100.0),
            height: percent(100.0),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            justify_content: match screen {
                Screen::Running => JustifyContent::SpaceBetween,
                _ => JustifyContent::Center,
            },
            padding: UiRect::all(px(28.0)),
            ..default()
        },
        BackgroundColor(background),
    ));
    if let Some(camera) = camera {
        root.insert(UiTargetCamera(camera));
    }

    match screen {
        Screen::MainMenu => {
            root.with_children(|parent| {
                parent.spawn(text_bundle("RACETRAL", 60.0, ACCENT));
                parent.spawn(text_bundle("Physics playground", 25.0, MUTED_TEXT));
                parent.spawn(button_bundle(
                    "free_play",
                    "Free play",
                    AppAction::Unavailable("Free play is not implemented yet.".to_string()),
                ));
                parent.spawn(button_bundle(
                    "sandbox",
                    "Sandbox",
                    AppAction::Unavailable(
                        "Sandbox is not implemented yet. Use Tests to explore physics.".to_string(),
                    ),
                ));
                parent.spawn(button_bundle("tests", "Tests", AppAction::ShowTests));
                if let Some(notice) = notice {
                    parent.spawn(text_bundle(notice, 19.0, MUTED_TEXT));
                }
            });
        }
        Screen::Tests => {
            root.with_children(|parent| {
                parent.spawn(text_bundle("Physics tests", 48.0, ACCENT));
                parent.spawn(text_bundle(
                    "Choose a test to watch it run",
                    22.0,
                    MUTED_TEXT,
                ));
                for test in &registry.tests {
                    parent.spawn(test_button_bundle(test));
                }
                if let Some(notice) = notice {
                    parent.spawn(text_bundle(notice, 18.0, MUTED_TEXT));
                }
                parent.spawn(button_bundle(
                    "main_menu",
                    "Main menu",
                    AppAction::ShowMainMenu,
                ));
            });
        }
        Screen::Running => {
            let test_name = registry
                .get(selected_test.as_deref().unwrap_or_default())
                .map(|test| test.name.clone())
                .unwrap_or_else(|| "Physics test".to_string());
            root.with_children(|parent| {
                parent.spawn((
                    Node {
                        width: percent(100.0),
                        padding: UiRect::all(px(18.0)),
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.025, 0.035, 0.055, 0.88)),
                    children![
                        text_bundle(test_name, 30.0, TEXT),
                        (
                            Text::new("tick 0 | running"),
                            TextFont {
                                font_size: FontSize::Px(21.0),
                                ..default()
                            },
                            TextColor(MUTED_TEXT),
                            PlaybackTickLabel,
                        )
                    ],
                ));
                // Keep the controls and help in one bottom group. With three
                // direct children, SpaceBetween would put the controls across
                // the middle of the simulation and hide the test subject.
                let mut bottom = parent.spawn((
                    Node {
                        width: percent(100.0),
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Center,
                        padding: UiRect::all(px(18.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.025, 0.035, 0.055, 0.88)),
                ));
                bottom.with_children(|bottom| {
                    bottom.spawn((
                        Node {
                            width: percent(100.0),
                            justify_content: JustifyContent::Center,
                            ..default()
                        },
                        children![
                            sized_button_bundle(
                                "pause",
                                "Pause / resume",
                                AppAction::TogglePause,
                                210.0,
                                52.0,
                                20.0
                            ),
                            sized_button_bundle(
                                "restart",
                                "Restart",
                                AppAction::Restart,
                                210.0,
                                52.0,
                                20.0
                            ),
                            sized_button_bundle(
                                "test_list",
                                "Tests",
                                AppAction::Back,
                                210.0,
                                52.0,
                                20.0,
                            ),
                            sized_button_bundle(
                                "menu",
                                "Main menu",
                                AppAction::ShowMainMenu,
                                210.0,
                                52.0,
                                20.0
                            )
                        ],
                    ));
                    bottom.spawn((
                        Text::new("Space pause  R restart  Esc tests"),
                        TextFont {
                            font_size: FontSize::Px(16.0),
                            ..default()
                        },
                        TextColor(MUTED_TEXT),
                    ));
                });
            });
        }
    }
}

fn update_playback_labels(
    player: Res<TestPlayer>,
    physics: Res<PhysicsWorld>,
    mut labels: Query<(&mut Text, Option<&PlaybackTickLabel>)>,
) {
    let status = if player.completed {
        "complete"
    } else if player.paused {
        "paused"
    } else {
        "running"
    };
    let benchmark = player.current.as_ref().is_some_and(|test| test.benchmark);
    let ms_per_step = if player.benchmark_steps > 0 {
        player.benchmark_elapsed.as_secs_f64() * 1000.0 / player.benchmark_steps as f64
    } else {
        0.0
    };
    for (mut text, tick_label) in &mut labels {
        if tick_label.is_some() {
            text.0 = if benchmark {
                format!(
                    "tick {} | {status} | {ms_per_step:.3} ms/step",
                    physics.tick
                )
            } else {
                format!("tick {} | {status}", physics.tick)
            };
        }
    }
}

fn keyboard_actions(
    keys: Res<ButtonInput<KeyCode>>,
    ui: Res<UiState>,
    mut actions: MessageWriter<AppAction>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        match ui.screen {
            Some(Screen::Running) => {
                actions.write(AppAction::Back);
            }
            Some(Screen::Tests) => {
                actions.write(AppAction::ShowMainMenu);
            }
            _ => {}
        }
    }
    if ui.screen == Some(Screen::Running) {
        if keys.just_pressed(KeyCode::Space) {
            actions.write(AppAction::TogglePause);
        }
        if keys.just_pressed(KeyCode::KeyR) {
            actions.write(AppAction::Restart);
        }
    }
}

fn update_button_appearance(
    mut buttons: Query<(&Hovered, Has<Pressed>, &mut BackgroundColor), With<Button>>,
) {
    for (hovered, pressed, mut color) in &mut buttons {
        color.0 = if pressed {
            BUTTON_PRESSED
        } else if hovered.get() {
            BUTTON_HOVER
        } else {
            BUTTON
        };
    }
}
