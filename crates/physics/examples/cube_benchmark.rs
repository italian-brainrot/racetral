use std::time::Instant;

use racetral_physics::{Body, Quat, Shape, Vec3, World};

fn main() {
    let steps = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>().expect("steps must be a number"))
        .unwrap_or(60);
    assert!(steps > 0, "steps must be greater than zero");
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

    // A 10 x 10 x 10 lattice stresses both broad-phase culling and contact
    // solving, while remaining deterministic and easy to reproduce.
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

    let start = Instant::now();
    for _ in 0..steps {
        world.step(1.0 / 120.0);
    }
    let elapsed = start.elapsed();
    let finite = world.bodies().all(|body| {
        body.position.is_finite()
            && body.rotation.is_finite()
            && body.linear_velocity.is_finite()
            && body.angular_velocity.is_finite()
    });
    println!(
        "1000 cubes + floor: {steps} steps in {:.3?} ({:.3?}/step), finite={finite}, broad-phase candidates={}",
        elapsed,
        elapsed.div_f32(steps as f32),
        world.broad_phase_candidate_pairs
    );
    let sample = world.bodies().nth(1).unwrap();
    println!(
        "sample cube: position={:?}, velocity={:?}",
        sample.position, sample.linear_velocity
    );
    assert!(finite);
}
