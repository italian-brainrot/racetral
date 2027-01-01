use racetral_physics::{Body, Quat, Shape, Vec3, World};

const DT: f32 = 1.0 / 120.0;

fn floor(friction: f32) -> Body {
    let mut body = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(30.0, 0.5, 30.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    body.friction = friction;
    body
}

fn spinning_cylinder(friction: f32) -> Body {
    let mut body = Body::new(
        "cylinder",
        Shape::Cylinder {
            radius: 0.5,
            half_height: 0.75,
        },
        Vec3::new(0.0, 0.5, 0.0),
        Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        2.0,
    )
    .unwrap();
    body.friction = friction;
    body.angular_velocity = Vec3::NEG_Z * 12.0;
    body
}

fn rolling_world(friction: f32) -> (World, racetral_physics::BodyId) {
    let mut world = World::default();
    // Keep the integration resolution identical across the friction sweep.
    world.max_substeps = 4;
    world.spawn(floor(friction)).unwrap();
    // Vary the surface while keeping the cylinder's friction fixed. The
    // solver combines the two coefficients, so this exercises that path too.
    let cylinder = world.spawn(spinning_cylinder(0.8)).unwrap();
    (world, cylinder)
}

#[test]
fn high_friction_spin_transitions_to_stable_rolling() {
    let (mut world, cylinder) = rolling_world(1.0);
    let mut min_height = f32::INFINITY;
    let mut max_height = f32::NEG_INFINITY;
    for _ in 0..1200 {
        world.step(DT);
        let body = world.get(cylinder).unwrap();
        assert!(body.position.is_finite());
        assert!(body.linear_velocity.is_finite());
        assert!(body.angular_velocity.is_finite());
        min_height = min_height.min(body.position.y);
        max_height = max_height.max(body.position.y);
    }
    let body = world.get(cylinder).unwrap();
    println!(
        "high friction: position={:?}, linear={:?}, angular={:?}, height range={min_height}..{max_height}",
        body.position, body.linear_velocity, body.angular_velocity
    );
    assert!(body.position.y > 0.45 && body.position.y < 0.55);
    assert!(max_height - min_height < 0.03);
    assert!(body.linear_velocity.x > 1.0);
    assert!(body.linear_velocity.y.abs() < 0.01);
    assert!(body.angular_velocity.x.abs() < 0.01);
    assert!(body.angular_velocity.y.abs() < 0.01);
    let rolling_speed = -body.angular_velocity.z * 0.5;
    assert!((body.linear_velocity.x - rolling_speed).abs() < 0.35);
}

#[test]
fn spinning_cylinder_drops_and_rolls_without_bouncing() {
    let (mut world, cylinder) = rolling_world(1.0);
    world.get_mut(cylinder).unwrap().position.y = 1.5;
    let mut landed = false;
    let mut max_height_after_landing = f32::NEG_INFINITY;
    for _ in 0..480 {
        world.step(DT);
        let body = world.get(cylinder).unwrap();
        if body.position.y < 0.55 {
            landed = true;
        }
        if landed {
            max_height_after_landing = max_height_after_landing.max(body.position.y);
        }
    }
    let body = world.get(cylinder).unwrap();
    println!(
        "dropped cylinder: position={:?}, linear={:?}, angular={:?}, max after landing={max_height_after_landing}",
        body.position, body.linear_velocity, body.angular_velocity
    );
    assert!(landed);
    assert!(max_height_after_landing < 0.65);
    assert!(body.position.y > 0.45 && body.position.y < 0.55);
    assert!(body.linear_velocity.x > 1.0);
}

#[test]
fn vertical_cylinder_rests_on_its_flat_cap() {
    let mut world = World::default();
    world.max_substeps = 4;
    world.spawn(floor(0.8)).unwrap();
    let cylinder = world
        .spawn(
            Body::new(
                "vertical-cylinder",
                Shape::Cylinder {
                    radius: 0.5,
                    half_height: 0.75,
                },
                Vec3::new(0.0, 1.5, 0.0),
                Quat::IDENTITY,
                2.0,
            )
            .unwrap(),
        )
        .unwrap();
    for _ in 0..240 {
        world.step(DT);
    }
    let body = world.get(cylinder).unwrap();
    println!(
        "vertical cylinder: position={:?}, velocity={:?}",
        body.position, body.linear_velocity
    );
    assert!(body.position.y > 0.70 && body.position.y < 0.80);
    assert!(body.linear_velocity.length() < 0.1);
}

#[test]
fn zero_friction_surface_preserves_spin_without_rolling_acceleration() {
    let (mut world, cylinder) = rolling_world(0.0);
    for _ in 0..120 {
        world.step(DT);
    }
    let body = world.get(cylinder).unwrap();
    println!(
        "zero friction: position={:?}, linear={:?}, angular={:?}",
        body.position, body.linear_velocity, body.angular_velocity
    );
    assert!(body.position.y > 0.45 && body.position.y < 0.55);
    assert!(body.linear_velocity.x.abs() < 1.0e-4);
    assert!((body.angular_velocity.z + 12.0).abs() < 1.0e-3);
}

#[test]
fn low_friction_spin_slides_instead_of_gripping_instantly() {
    let (mut world, cylinder) = rolling_world(0.02);
    for _ in 0..120 {
        world.step(DT);
    }
    let body = world.get(cylinder).unwrap();
    println!(
        "low friction: position={:?}, linear={:?}, angular={:?}",
        body.position, body.linear_velocity, body.angular_velocity
    );
    assert!(body.position.y > 0.45 && body.position.y < 0.55);
    assert!(body.linear_velocity.x > 0.0);
    let rolling_speed = -body.angular_velocity.z * 0.5;
    assert!((body.linear_velocity.x - rolling_speed).abs() > 0.5);
}
