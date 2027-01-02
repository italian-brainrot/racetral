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
            +---- rigid commands / World::step ----> PhysicsWorld
            |                                      |
            |                                      v
            |                              racetral-physics (pure Rust)
            |
            +---- spawn_model ----> ModelLibrary / ModelAssets
            |                         (synchronous GLB import)
            |                         |
            |                         +---- SoftBody prototype ----> PhysicsWorld
            |
            +---- read-only rigid transforms and SoftBody render positions
            |                                      |
            |                                      v
            |                               Rendering + model_rendering
```

`racetral-physics` does not depend on Bevy, ECS entities, windows, assets, or
render targets. Its public API includes `World`, `Body`, `BodyId`, `SoftBody`,
`SoftBodyId`, `RevoluteJointId`, `Shape`, `MeshData`, `DeformationSettings`,
`DeformationVariant`, `Vec3`, and `Quat`. A frontend decides when to call
`World::step`; rendering only reads body state. `World::add_revolute_joint`
connects rigid bodies with a free axle spin, and `World::apply_torque` queues
world-space torque for a fixed step.

The Bevy adapter module in `src/physics.rs` defines the world and model
resources. `PhysicsWorld` owns the `World`; `ModelAssets` contains the
synchronous `ModelLibrary` and cached rest-pose deformation templates, and
`ModelInstances` tracks visual instances. Templates are keyed by model, selected
parts, and layout-affecting settings; each spawned instance gets its own
transformed `SoftBody` clone. Visual entities are not the source of simulation
truth.

`src/model.rs` is the application-side GLB importer. It uses Bevy math types but
requires neither a window nor a renderer, so physics-only `--no-render` runs can
load the same assets. `src/model_rendering.rs` is the presentation adapter: it
groups imported primitives by material, preserves UV/source-vertex mappings,
and uploads positions read from `SoftBody::render_positions`. The physics
collision LOD is not the render mesh. Normals are refreshed from deformed
geometry periodically.

`src/action.rs` defines the actions shared by mouse buttons and headless
commands. `src/app.rs` owns screen state, the built-in test registry, and
`TestPlayer`. `src/test_defs.rs` generates the large cube benchmark, jointed car,
and three-variant deformation scenes. Both menu and scenario input paths
ultimately use the same application actions and physics world; model spawning,
crush, scale, and reset are also supported by the test player. The
`benchmark_deformation` command is a harness-level direct physics benchmark,
not a rendered frame benchmark.

This separation is intentional: a future session can replace broad phase,
narrow phase, contact solving, sleeping, CCD, or deformation code without
changing the scenario format or renderer. In particular, the physics crate owns
simulation state while GLB/material/image data and Bevy mesh upload remain in
the application layer.

## Frame order in the headless app

The executable manually pumps Bevy with `App::update`; it does not start a
winit event loop or create an OS window. Each pumped frame runs:

1. One harness/automation command (a legacy `step` command can advance many
   fixed physics ticks immediately).
2. Application actions, including button activation and test selection.
3. The active test player, which coalesces setup commands and advances fixed
   playback ticks. Headless playback advances one tick per pumped frame.
4. UI reconciliation, model visual spawn/synchronization, and ordinary
   transform/camera synchronization in `PostUpdate`.
5. The offscreen render graph, GPU wait/poll, and asynchronous screenshot
   observer polling.

`World::step` advances the rigid-body substeps and then the soft-body solver and
contact passes. Ordinary soft-body contacts treat rigid bodies as kinematic
obstacles and do not apply a two-way response. Attached soft wheels instead run
inside the rigid substep loop with a mutable carrier and two-way dynamic-obstacle
reactions. See [PHYSICS.md](PHYSICS.md) for the solver and collision
boundaries and [SOFT_WHEELS.md](SOFT_WHEELS.md) for the wheel adapter.

A screenshot command pauses command processing and playback until its observer
has saved the image. `wait_for_test` uses the physics tick rather than wall
clock time, so a screenshot requested after `wait_for_test` captures the exact
requested simulation state. Windowed mode uses the normal winit event loop and
a fixed-timestep accumulator instead. With `--no-render`, model import and
soft-body simulation still run, but the model rendering plugin and screenshot
capture are omitted.

## Gameplay boundary

There is deliberately no complete vehicle, race, career, or gameplay system in
this stage. Revolute joints, torque, and soft-body deformation are physics
primitives, not a vehicle abstraction. `spawn_model` creates one combined soft
body from the selected GLB primitives; it does not create independent chassis,
wheel, suspension, driver, or controller simulations. Future gameplay code
should issue physics operations through the world API and should not put
simulation state in rendering components.
