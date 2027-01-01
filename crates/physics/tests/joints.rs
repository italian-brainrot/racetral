use racetral_physics::{Body, Quat, Shape, Vec3, World};

#[test]
fn queued_torque_is_integrated_once_per_fixed_step() {
    let mut world = World::new(Vec3::ZERO);
    world.base_substeps = 4;
    world.max_substeps = 4;
    let body = world
        .spawn(
            Body::new(
                "body",
                Shape::Sphere { radius: 0.5 },
                Vec3::ZERO,
                Quat::IDENTITY,
                2.0,
            )
            .unwrap(),
        )
        .unwrap();
    let inverse_inertia = world.get(body).unwrap().inv_inertia_local().x;
    world.apply_torque(body, Vec3::X * 3.0).unwrap();
    world.step(0.2);

    let expected = 3.0 * 0.2 * inverse_inertia;
    let angular_velocity = world.get(body).unwrap().angular_velocity;
    assert!((angular_velocity.x - expected).abs() < 1.0e-4);
    assert!(angular_velocity.y.abs() < 1.0e-5 && angular_velocity.z.abs() < 1.0e-5);

    world.step(0.2);
    let after_second_step = world.get(body).unwrap().angular_velocity;
    assert!((after_second_step - angular_velocity).length() < 1.0e-5);
}

#[test]
fn revolute_joint_holds_anchor_while_allowing_axle_spin() {
    let mut world = World::new(Vec3::ZERO);
    world.base_substeps = 4;
    world.max_substeps = 4;
    let anchor = world
        .spawn(
            Body::static_body(
                "anchor",
                Shape::Box {
                    half_extents: Vec3::splat(0.2),
                },
                Vec3::ZERO,
                Quat::IDENTITY,
            )
            .unwrap(),
        )
        .unwrap();
    let wheel = world
        .spawn(
            Body::new(
                "wheel",
                Shape::Cylinder {
                    radius: 0.5,
                    half_height: 0.25,
                },
                Vec3::Y,
                Quat::IDENTITY,
                2.0,
            )
            .unwrap(),
        )
        .unwrap();
    world
        .add_revolute_joint(anchor, wheel, Vec3::Y, Vec3::ZERO, Vec3::Y, Vec3::Y)
        .unwrap();
    world.apply_torque(wheel, Vec3::Y * 2.0).unwrap();
    world.step(0.1);
    for _ in 0..9 {
        world.step(0.1);
    }

    let wheel_body = world.get(wheel).unwrap();
    assert!((wheel_body.position - Vec3::Y).length() < 1.0e-3);
    assert!((wheel_body.angular_velocity.y - 0.8).abs() < 1.0e-3);
    assert!(wheel_body.angular_velocity.x.abs() < 1.0e-3);
    assert!(wheel_body.angular_velocity.z.abs() < 1.0e-3);
}
