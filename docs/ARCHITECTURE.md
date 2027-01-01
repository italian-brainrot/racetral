# Architecture

## Dependency direction

```text
scenarios / menu buttons / headless commands
            |
            v
       Harness (automation and screenshots)
            |
            v
       App actions + TestPlayer
            |
            v
       PhysicsWorld (Bevy resource)
            |
            v
       racetral-physics (pure Rust)
            |
            +---- read-only body snapshots ----> Rendering (Bevy)
```

`racetral-physics` does not depend on Bevy, ECS entities, windows, assets, or
render targets. Its public API is `World`, `Body`, `BodyId`, `RevoluteJointId`,
`Shape`, `Vec3`, and `Quat`. A frontend decides when to call `World::step`;
rendering only reads body state. `World::add_revolute_joint` connects rigid
bodies with a free axle spin, and `World::apply_torque` queues world-space
torque for a fixed step.

The Bevy adapter in `src/physics.rs` owns the world as a resource. Visual
entities have a `BodyVisual` component containing a `BodyId`; they are not the
source of simulation truth. `src/rendering.rs` creates and removes visual
entities and copies transforms after physics commands have run.

`src/action.rs` defines the actions shared by mouse buttons and headless
commands. `src/app.rs` owns screen state, the built-in test registry, and
`TestPlayer`. `src/test_defs.rs` generates the large cube benchmark and the
jointed car scenes from the same parameters as their Rust regressions. Both
input paths eventually apply the same `AppAction`, so menu navigation and
playback do not have separate headless implementations.

This separation is intentional: a future session can replace broad phase,
narrow phase, contact solving, sleeping, CCD, or soft-body code without changing
the scenario format or renderer.

## Frame order in the headless app

The executable manually pumps Bevy with `App::update`; it does not start a
winit event loop or create an OS window. Each pumped frame runs:

1. One harness/automation command (a legacy `step` command can advance many
   fixed physics ticks immediately).
2. Application actions, including button activation and test selection.
3. The active test player, which coalesces setup commands and advances fixed
   playback ticks. Headless playback advances one tick per pumped frame.
4. UI reconciliation and transform/camera synchronization in `PostUpdate`.
5. The offscreen render graph, GPU wait/poll, and asynchronous screenshot
   observer polling.

A screenshot command pauses command processing and playback until its observer
has saved the image. `wait_for_test` uses the physics tick rather than wall
clock time, so a screenshot requested after `wait_for_test` captures the exact
requested simulation state. Windowed mode uses the normal winit event loop and
a fixed-timestep accumulator instead.

## Gameplay boundary

There is deliberately no complete vehicle, race, career, or gameplay system in
this stage. Revolute joints and torque are physics primitives, not a vehicle
abstraction. Future gameplay code should issue physics operations through the
world API and should not put simulation state in rendering components.
