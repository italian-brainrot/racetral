# Physics engine status

This is the first rigid-body stage, not a vehicle physics implementation.

## Current features

- Fixed-step, renderer-independent `World` with stable body IDs.
- Static and dynamic boxes, spheres, and capsules.
- Mass-derived inverse mass and local inverse inertia.
- Gravity, linear/angular damping, friction, restitution, and initial velocities.
- AABB broad phase and analytic sphere contacts, SAT/face-clipped box contacts,
  segment-based capsule contacts, and sampled capsule/box contacts.
- Sequential impulses with accumulated normal and Coulomb friction impulses.
- Restitution gated below impact speed to avoid resting jitter.
- Positional correction with a contact slop and motion-adaptive substeps.

## Deliberate boundaries

The physics crate has no rendering or gameplay dependencies. It does not yet
implement vehicle wheels, suspension, deformation, soft bodies, joints,
terrain meshes, sleeping, or a complete swept continuous-collision solver.
Capsule/box collision uses a bounded union-of-spheres approximation, capsule
inertia is approximated by a bounding box, and capsule/capsule currently has a
single-point manifold (parallel capsule manifolds need more work). These are
documented starting points, not claims of production accuracy.

The next physics iterations should focus on regression tests for rotated and
stacked bodies, warm starting, sleeping, CCD, and then the vehicle-specific
contact model. Gameplay and rendering should continue to consume the same
world API as the headless harness.
