# Architecture

## Dependency direction

```text
scenarios / future gameplay
            |
            v
       Harness (application control)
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
rendering only reads body state. `World::add_revolute_joint` connects rigid bodies with a free axle
spin, and `World::apply_torque` queues world-space torque for a fixed step.

The Bevy adapter in `src/physics.rs` owns the world as a resource. Visual
entities have a `BodyVisual` component containing a `BodyId`; they are not the
source of simulation truth. `src/rendering.rs` creates and removes visual
entities and copies transforms after physics commands have run.

This separation is intentional: a future session can replace broad phase,
narrow phase, contact solving, sleeping, CCD, or soft-body code without changing
the scenario format or renderer.

## Frame order in the headless app

The executable manually pumps Bevy with `App::update`; it does not start a
winit event loop. Each pumped frame runs:

1. One harness command (a `step` command can advance many fixed physics ticks).
2. Rendering reconciliation and transform/camera synchronization in `PostUpdate`.
3. The offscreen render graph.
4. GPU wait/poll and asynchronous screenshot observer polling.

A screenshot command pauses command processing until its observer has saved the
image. This makes scenario ordering deterministic even though GPU readback is
asynchronous.

## Gameplay boundary

There is deliberately no complete vehicle, race, career, or gameplay system in
this stage. Revolute joints and torque are physics primitives, not a vehicle
abstraction. Future gameplay code should issue physics operations through the
world API and should not put simulation state in rendering components.
