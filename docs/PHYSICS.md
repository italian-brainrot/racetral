# Physics engine status

This is the first rigid-body and constraint stage, not a complete vehicle
physics implementation.

## Current features

- Fixed-step, renderer-independent `World` with stable body IDs.
- Static and dynamic boxes, spheres, capsules, and cylinders (local Y axis).
- Mass-derived inverse mass and local inverse inertia.
- Gravity, linear/angular damping, friction, restitution, and initial velocities.
- Deterministic spatial-hash broad phase with a separate large-AABB path and
  analytic sphere contacts, SAT/face-clipped box contacts, support-feature
  cylinder/box manifolds, segment-based curved contacts, and sampled
  capsule/box contacts.
- Sequential impulses with accumulated normal and Coulomb friction impulses.
- Rigid revolute joints with fixed anchors, aligned axle axes, and free spin
  around the axle. Joint correction is solved together with contacts.
- Queued world-space torque, integrated over the substeps of one fixed step;
  equal-and-opposite torques can be queued on two bodies for a motor reaction.
- Restitution gated below impact speed to avoid resting jitter.
- Positional correction with a contact slop and motion-adaptive substeps.

## Deliberate boundaries

The physics crate has no rendering or gameplay dependencies. It does not yet
implement a complete vehicle, suspension, deformation, soft bodies, collision
filtering for jointed assemblies, terrain meshes, sleeping, or a complete swept
continuous-collision solver.
Capsule/box collision uses a bounded union-of-spheres approximation, capsule
inertia is approximated by a bounding box, and capsule/capsule currently has a
single-point manifold (parallel capsule manifolds need more work). These are
documented starting points, not claims of production accuracy.

Cylinder/box contacts use support features for flat face contacts: a line
along the side and a sampled disk manifold on a cap. Other cylinder pairs
currently use the capsule-style curved-segment approximation, and cylinder
edge/edge cases
still need a dedicated manifold. These are starting points, not claims of
production accuracy.

## Regression and performance tests

- `crates/physics/tests/rolling.rs` covers high, low, and zero surface friction,
  spin-to-roll transition, dropping without bounce, and flat-cap support.
- `crates/physics/tests/joints.rs` covers fixed-step torque integration and a
  revolute joint holding its anchor while allowing free axle spin.
- `crates/physics/tests/vehicle.rs` builds a box chassis with four independent
  cylinder wheels and rigid, zero-travel joints. It applies 1000 N·m to both
  rear wheels (with chassis reaction), checks early longitudinal slip, and
  verifies that the wheels do not bounce or separate from their anchors.
- `crates/physics/tests/cubes.rs` runs a deterministic 10 × 10 × 10 lattice of
  1,000 dynamic cubes and checks finite transforms, bounded speeds, floor
  containment, and a subquadratic broad-phase candidate count.
- `crates/physics/examples/cube_benchmark.rs` is the repeatable wall-clock
  benchmark. Run it in release mode for meaningful numbers:

  ```bash
  cargo run -p racetral-physics --release --example cube_benchmark -- 120
  ```

The broad phase reports its most recent candidate count as
`World::broad_phase_candidate_pairs`; this is a diagnostic, not a solver
accuracy guarantee.

The interactive Tests menu also exposes visual versions of sphere settling,
box stacking, and cylinder rolling in `scenarios/tests/`, plus the 1,000-cube
benchmark and four-wheel car regression generated in `src/test_defs.rs`.
These use the same physics world and scenario commands as the headless
harness; they are not a separate rendering-only simulation. The car scenario
uses revolute joints and per-step torque just like `tests/vehicle.rs`, and the
cube menu entry reports benchmark timing and broad-phase diagnostics.

The next physics iterations should focus on rotated/stacked body regression
tests, warm starting, sleeping, CCD, and then the vehicle-specific contact
model. Gameplay and rendering should continue to consume the same world API
as the headless harness.
