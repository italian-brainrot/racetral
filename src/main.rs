use std::{env, io::Read, path::PathBuf, process::ExitCode};

use bevy::{
    prelude::*,
    render::{RenderPlugin, render_resource::PollType, renderer::RenderDevice},
    window::{ExitCondition, Window, WindowPlugin, WindowResolution},
    winit::WinitPlugin,
};
use racetral::{
    app::{AppPlugin, Screen, UiState},
    harness::{Harness, HarnessPlugin, Scenario},
    model_rendering::ModelRenderingPlugin,
    physics::{PhysicsPlugin, PhysicsWorld},
    rendering::{RenderConfig, RenderingPlugin},
};
use racetral_physics::World;

struct Cli {
    scenario: Option<String>,
    output_dir: PathBuf,
    headless: bool,
    render: bool,
    width: u32,
    height: u32,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("racetral: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        print_help();
        return Ok(());
    };
    let scenario = match cli.scenario.as_deref() {
        Some("-") => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|error| format!("cannot read scenario from stdin: {error}"))?;
            Some(
                serde_json::from_str(&text)
                    .map_err(|error| format!("invalid scenario JSON: {error}"))?,
            )
        }
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|error| format!("cannot read scenario '{path}': {error}"))?;
            Some(
                serde_json::from_str(&text)
                    .map_err(|error| format!("invalid scenario JSON: {error}"))?,
            )
        }
        None => None,
    };

    let mut app = build_app(&cli, scenario)?;
    if !cli.headless {
        // Winit owns the windowed event loop and creates the primary window.
        app.run();
        return Ok(());
    }

    // We own the update loop in headless mode. In particular, no winit event
    // loop or OS window is started, even when rendering is enabled.
    app.finish();
    app.cleanup();
    let mut frames = 0_u64;
    loop {
        app.update();
        if cli.render {
            app.world()
                .resource::<RenderDevice>()
                .wgpu_device()
                .poll(PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| format!("GPU frame failed: {error}"))?;
        }
        let (done, error) = {
            let mut harness = app.world_mut().resource_mut::<Harness>();
            harness.poll_screenshot();
            (harness.done, harness.error.clone())
        };
        if let Some(error) = error {
            return Err(error);
        }
        if done {
            return Ok(());
        }
        frames += 1;
        if frames > 100_000 {
            return Err("headless harness exceeded 100000 frames".into());
        }
    }
}

fn build_app(cli: &Cli, scenario: Option<Scenario>) -> Result<App, String> {
    let has_scenario = scenario.is_some();
    let gravity = scenario
        .as_ref()
        .map(Scenario::gravity_vector)
        .transpose()?
        .unwrap_or_else(|| Vec3::new(0.0, -9.81, 0.0));
    let camera = scenario
        .as_ref()
        .map(|scenario| scenario.camera)
        .unwrap_or_default();
    let mut harness = Harness::new(scenario.unwrap_or_default(), cli.output_dir.clone())?;
    harness.headless = cli.headless;
    harness.render_enabled = cli.render;
    harness.wait_for_commands = !cli.headless;

    let mut app = App::new();
    if cli.render {
        if cli.headless {
            // The UI feature includes winit for normal launches. Disable it
            // explicitly in headless mode so merely building DefaultPlugins
            // does not connect to a display or create an event loop.
            app.add_plugins(
                DefaultPlugins
                    .build()
                    .disable::<WinitPlugin>()
                    .set(WindowPlugin {
                        primary_window: None,
                        exit_condition: ExitCondition::DontExit,
                        ..default()
                    })
                    .set(RenderPlugin {
                        synchronous_pipeline_compilation: true,
                        ..default()
                    }),
            );
        } else {
            app.add_plugins(DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Racetral".to_string(),
                    resolution: WindowResolution::new(cli.width, cli.height),
                    ..default()
                }),
                ..default()
            }));
        }
    } else {
        // MinimalPlugins supplies Time and task pools without assets, UI, a
        // renderer, or a window for fast physics-only automation.
        app.add_plugins(MinimalPlugins);
    }

    let initial_screen = if cli.headless && has_scenario {
        None
    } else {
        Some(Screen::MainMenu)
    };
    app.insert_resource(UiState::new(initial_screen))
        .insert_resource(PhysicsWorld(World::new(gravity)))
        .insert_resource(harness)
        .add_plugins(PhysicsPlugin)
        .add_plugins(HarnessPlugin);
    if cli.render {
        app.add_plugins(RenderingPlugin {
            config: RenderConfig {
                width: cli.width,
                height: cli.height,
                camera,
                headless: cli.headless,
            },
        })
        .add_plugins(ModelRenderingPlugin);
    }
    app.add_plugins(AppPlugin {
        ui_enabled: cli.render,
    });
    if cli.render {
        // Lay out against a 1280×720 design canvas and scale down for small
        // offscreen captures instead of cropping buttons and labels.
        let ui_scale = (cli.width as f32 / 1280.0)
            .min(cli.height as f32 / 720.0)
            .min(1.0);
        app.insert_resource(UiScale(ui_scale));
    }
    Ok(app)
}

fn parse_args() -> Result<Option<Cli>, String> {
    let mut cli = Cli {
        scenario: None,
        output_dir: PathBuf::from("artifacts/headless"),
        headless: false,
        render: true,
        width: 1280,
        height: 720,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--headless" => cli.headless = true,
            "--no-render" => {
                cli.headless = true;
                cli.render = false;
            }
            "--scenario" => {
                cli.scenario = Some(
                    args.next()
                        .ok_or_else(|| "--scenario requires a path or '-'".to_string())?,
                );
                // Supplying a scenario has always implied the manually
                // pumped headless runner, even without an explicit flag.
                cli.headless = true;
            }
            "--output-dir" => {
                cli.output_dir = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--output-dir requires a path".to_string())?,
                );
            }
            "--width" => {
                cli.width = parse_dimension(
                    &args
                        .next()
                        .ok_or_else(|| "--width requires a positive integer".to_string())?,
                    "--width",
                )?;
            }
            "--height" => {
                cli.height = parse_dimension(
                    &args
                        .next()
                        .ok_or_else(|| "--height requires a positive integer".to_string())?,
                    "--height",
                )?;
            }
            _ => return Err(format!("unknown argument '{arg}'; use --help")),
        }
    }
    if cli.headless && cli.scenario.is_none() {
        return Err("--scenario is required in headless mode; use --help for an example".into());
    }
    std::fs::create_dir_all(&cli.output_dir).map_err(|error| {
        format!(
            "cannot create output directory '{}': {error}",
            cli.output_dir.display()
        )
    })?;
    Ok(Some(cli))
}

fn parse_dimension(value: &str, flag: &str) -> Result<u32, String> {
    let value = value
        .parse::<u32>()
        .map_err(|_| format!("{flag} requires a positive integer"))?;
    if value == 0 {
        return Err(format!("{flag} requires a positive integer"));
    }
    Ok(value)
}

fn print_help() {
    println!(
        "Racetral physics playground\n\n\
         Usage:\n  racetral                         Open the interactive main menu\n  racetral --headless --scenario <file.json|-> [options]\n\n\
         Options:\n  --no-render             Run a scenario without a GPU renderer\n  --output-dir <path>     Output directory (default: artifacts/headless)\n  --width <pixels>        Window/offscreen image width (default: 1280)\n  --height <pixels>       Window/offscreen image height (default: 720)\n  -h, --help              Show this help\n\n\
         Headless scenarios use the in-engine JSON API for menu navigation,\n\
         test selection, playback, snapshots, and screenshots. No OS window\n\
         or window-manager input is required; see docs/HEADLESS.md."
    );
}
