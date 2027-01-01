use std::time::Instant;

use racetral_physics::{Body, Quat, Shape, Vec3, World};

fn cube_lattice() -> World {
    let mut world = World::default();
    world
        .spawn(
            Body::static_body(
                "floor",
                Shape::Box {
                    half_extents: Vec3::new(20.0, 0.5, 20.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
                Quat::IDENTITY,
            )
            .unwrap(),
        )
        .unwrap();

    for z in 0..10 {
        for y in 0..10 {
            for x in 0..10 {
                let mut body = Body::new(
                    format!("cube-{x}-{y}-{z}"),
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                    Vec3::new(
                        (x as f32 - 4.5) * 1.02,
                        0.5 + y as f32 * 1.02,
                        (z as f32 - 4.5) * 1.02,
                    ),
                    Quat::IDENTITY,
                    1.0,
                )
                .unwrap();
                body.friction = 0.8;
                world.spawn(body).unwrap();
            }
        }
    }
    world
}

#[test]
fn thousand_cubes_are_stable_with_a_subquadratic_broad_phase() {
    let mut world = cube_lattice();
    assert_eq!(world.len(), 1001);
    let start = Instant::now();
    for _ in 0..60 {
        world.step(1.0 / 120.0);
    }
    let elapsed = start.elapsed();

    assert_eq!(world.tick, 60);
    // An all-pairs broad phase examines 500,500 pairs for 1,001 bodies.
    // Keep a generous bound for different contact layouts while catching a
    // regression back to quadratic pair generation.
    assert!(
        world.broad_phase_candidate_pairs < 20_000,
        "broad phase generated {} candidate pairs",
        world.broad_phase_candidate_pairs
    );

    let mut min_y = f32::INFINITY;
    let mut max_speed: f32 = 0.0;
    for body in world.bodies() {
        assert!(
            body.position.is_finite(),
            "non-finite position for {}",
            body.name
        );
        assert!(
            body.rotation.is_finite(),
            "non-finite rotation for {}",
            body.name
        );
        assert!(
            body.linear_velocity.is_finite() && body.angular_velocity.is_finite(),
            "non-finite velocity for {}",
            body.name
        );
        if !body.is_static {
            min_y = min_y.min(body.position.y);
            max_speed = max_speed.max(body.linear_velocity.length());
        }
    }
    assert!(min_y > -0.25, "cubes fell through the floor: min y={min_y}");
    assert!(max_speed < 20.0, "cubes gained runaway speed: {max_speed}");
    println!(
        "1000 cubes: 60 steps in {elapsed:.3?}, candidates={}, min_y={min_y}, max_speed={max_speed}",
        world.broad_phase_candidate_pairs
    );
}
