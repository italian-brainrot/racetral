use std::{env, io::Read, path::PathBuf, process::ExitCode};

use bevy::{
    prelude::*,
    render::{RenderPlugin, render_resource::PollType, renderer::RenderDevice},
    window::{ExitCondition, WindowPlugin},
};
use racetral::{
    harness::{Harness, HarnessPlugin, Scenario},
    physics::{PhysicsPlugin, PhysicsWorld},
    rendering::{CameraPose, RenderConfig, RenderingPlugin},
};
use racetral_physics::World;

struct Cli {
    scenario: String,
    output_dir: PathBuf,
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
    let scenario_text = if cli.scenario == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("cannot read scenario from stdin: {error}"))?;
        text
    } else {
        std::fs::read_to_string(&cli.scenario)
            .map_err(|error| format!("cannot read scenario '{}': {error}", cli.scenario))?
    };
    let scenario: Scenario = serde_json::from_str(&scenario_text)
        .map_err(|error| format!("invalid scenario JSON: {error}"))?;
    let gravity = scenario.gravity_vector()?;
    std::fs::create_dir_all(&cli.output_dir).map_err(|error| {
        format!(
            "cannot create output directory '{}': {error}",
            cli.output_dir.display()
        )
    })?;
    let mut harness = Harness::new(scenario, cli.output_dir.clone())?;
    harness.render_enabled = cli.render;
    let mut app = App::new();

    if cli.render {
        app.add_plugins(
            DefaultPlugins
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
    }
    app.add_plugins(PhysicsPlugin)
        .insert_resource(PhysicsWorld(World::new(gravity)))
        .insert_resource(harness)
        .add_plugins(HarnessPlugin);
    if cli.render {
        app.add_plugins(RenderingPlugin {
            config: RenderConfig {
                width: cli.width,
                height: cli.height,
                camera: CameraPose::default(),
            },
        });
    }

    // We own the update loop. In particular, no winit event loop or OS window
    // is started, even when rendering is enabled.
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

fn parse_args() -> Result<Option<Cli>, String> {
    let mut scenario = None;
    let mut output_dir = PathBuf::from("artifacts/headless");
    let mut render = true;
    let mut width = 1280;
    let mut height = 720;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--headless" => {
                // Headless is the only mode; this flag is accepted to make
                // automation commands self-documenting.
            }
            "--no-render" => render = false,
            "--scenario" => {
                scenario = Some(
                    args.next()
                        .ok_or_else(|| "--scenario requires a path or '-'".to_string())?,
                );
            }
            "--output-dir" => {
                output_dir = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--output-dir requires a path".to_string())?,
                );
            }
            "--width" => {
                width = parse_dimension(
                    &args
                        .next()
                        .ok_or_else(|| "--width requires a positive integer".to_string())?,
                    "--width",
                )?;
            }
            "--height" => {
                height = parse_dimension(
                    &args
                        .next()
                        .ok_or_else(|| "--height requires a positive integer".to_string())?,
                    "--height",
                )?;
            }
            _ => return Err(format!("unknown argument '{arg}'; use --help")),
        }
    }
    let scenario = scenario.ok_or_else(|| "--scenario is required; use --help".to_string())?;
    Ok(Some(Cli {
        scenario,
        output_dir,
        render,
        width,
        height,
    }))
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
        "Racetral headless physics harness\n\n\
         Usage:\n  racetral --headless --scenario <file.json|-> [options]\n\n\
         Options:\n  --no-render             Run physics without a GPU renderer\n  --output-dir <path>     Output directory (default: artifacts/headless)\n  --width <pixels>        Offscreen image width (default: 1280)\n  --height <pixels>       Offscreen image height (default: 720)\n  -h, --help              Show this help\n\n\
         The app never creates an OS window. Commands and screenshots are\n\
         controlled by the scenario JSON API; see docs/HEADLESS.md."
    );
}
