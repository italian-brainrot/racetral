use racetral_physics::{Body, BodyId, Quat, Shape, Vec3, World};

const DT: f32 = 1.0 / 120.0;
const WHEEL_RADIUS: f32 = 0.4;

struct Vehicle {
    world: World,
    chassis: BodyId,
    wheels: [BodyId; 4],
    wheel_anchors: [Vec3; 4],
}

fn vehicle() -> Vehicle {
    let mut world = World::default();
    let mut floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(30.0, 0.5, 30.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    floor.friction = 1.0;
    world.spawn(floor).unwrap();

    // Keep the box low so the test measures contact stability rather than
    // intentionally wheelie-ing a high center of mass under rear torque.
    let chassis_position = Vec3::new(0.0, 0.65, 0.0);
    let mut chassis = Body::new(
        "chassis",
        Shape::Box {
            half_extents: Vec3::new(1.1, 0.1, 0.55),
        },
        chassis_position,
        Quat::IDENTITY,
        500.0,
    )
    .unwrap();
    chassis.friction = 0.8;
    let chassis = world.spawn(chassis).unwrap();

    let wheel_positions = [
        Vec3::new(-0.75, WHEEL_RADIUS, -0.85),
        Vec3::new(-0.75, WHEEL_RADIUS, 0.85),
        Vec3::new(0.75, WHEEL_RADIUS, -0.85),
        Vec3::new(0.75, WHEEL_RADIUS, 0.85),
    ];
    let mut wheels = [BodyId::INVALID; 4];
    let mut wheel_anchors = [Vec3::ZERO; 4];
    for (index, position) in wheel_positions.into_iter().enumerate() {
        let mut wheel = Body::new(
            format!("wheel-{index}"),
            Shape::Cylinder {
                radius: WHEEL_RADIUS,
                half_height: 0.15,
            },
            position,
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            12.0,
        )
        .unwrap();
        wheel.friction = 1.0;
        wheels[index] = world.spawn(wheel).unwrap();
        wheel_anchors[index] = position - chassis_position;
        world
            .add_revolute_joint(
                chassis,
                wheels[index],
                wheel_anchors[index],
                Vec3::ZERO,
                Vec3::Z,
                Vec3::Y,
            )
            .unwrap();
    }
    Vehicle {
        world,
        chassis,
        wheels,
        wheel_anchors,
    }
}

#[test]
fn rear_wheel_torque_produces_wheelspin_without_bouncing() {
    let mut vehicle = vehicle();
    let mut min_wheel_height = f32::INFINITY;
    let mut max_wheel_height = f32::NEG_INFINITY;
    let mut min_chassis_height = f32::INFINITY;
    let mut max_chassis_height = f32::NEG_INFINITY;
    let mut max_anchor_error: f32 = 0.0;
    let mut min_axle_alignment = 1.0_f32;
    for tick in 0..360 {
        if tick < 90 {
            for wheel in [vehicle.wheels[0], vehicle.wheels[1]] {
                vehicle
                    .world
                    .apply_torque(wheel, Vec3::NEG_Z * 1000.0)
                    .unwrap();
                vehicle
                    .world
                    .apply_torque(vehicle.chassis, Vec3::Z * 1000.0)
                    .unwrap();
            }
        }
        vehicle.world.step(DT);

        let chassis = vehicle.world.get(vehicle.chassis).unwrap();
        assert!(chassis.position.is_finite() && chassis.rotation.is_finite());
        assert!(chassis.linear_velocity.is_finite() && chassis.angular_velocity.is_finite());
        min_chassis_height = min_chassis_height.min(chassis.position.y);
        max_chassis_height = max_chassis_height.max(chassis.position.y);
        for (index, wheel_id) in vehicle.wheels.into_iter().enumerate() {
            let wheel = vehicle.world.get(wheel_id).unwrap();
            assert!(wheel.position.is_finite() && wheel.rotation.is_finite());
            assert!(wheel.linear_velocity.is_finite() && wheel.angular_velocity.is_finite());
            min_wheel_height = min_wheel_height.min(wheel.position.y);
            max_wheel_height = max_wheel_height.max(wheel.position.y);
            let expected = chassis.position + chassis.rotation * vehicle.wheel_anchors[index];
            max_anchor_error = max_anchor_error.max((wheel.position - expected).length());
            let chassis_axle = chassis.rotation * Vec3::Z;
            let wheel_axle = wheel.rotation * Vec3::Y;
            min_axle_alignment = min_axle_alignment.min(chassis_axle.dot(wheel_axle));
        }
        if tick == 30 {
            for wheel_id in [vehicle.wheels[0], vehicle.wheels[1]] {
                let wheel = vehicle.world.get(wheel_id).unwrap();
                let slip_x = wheel.linear_velocity.x + wheel.angular_velocity.z * WHEEL_RADIUS;
                assert!(
                    wheel.angular_velocity.z < -5.0,
                    "rear wheel did not spin up: {:?}",
                    wheel.angular_velocity
                );
                assert!(
                    slip_x < -1.0,
                    "rear wheel is rolling instead of spinning: slip_x={slip_x}"
                );
            }
        }
        if tick % 30 == 0 {
            let chassis = vehicle.world.get(vehicle.chassis).unwrap();
            let rear = vehicle.world.get(vehicle.wheels[0]).unwrap();
            println!(
                "tick={tick} chassis={:?} v={:?} rear=({:?}, {:?}, {:?}) heights={min_wheel_height}..{max_wheel_height} anchor={max_anchor_error} axle={min_axle_alignment}",
                chassis.position,
                chassis.linear_velocity,
                rear.position,
                rear.linear_velocity,
                rear.angular_velocity,
            );
        }
    }

    let chassis = vehicle.world.get(vehicle.chassis).unwrap();
    println!(
        "final chassis={:?} v={:?} w={:?}; chassis heights={min_chassis_height}..{max_chassis_height}, wheel heights={min_wheel_height}..{max_wheel_height}, anchor={max_anchor_error}, axle={min_axle_alignment}",
        chassis.position, chassis.linear_velocity, chassis.angular_velocity
    );
    assert!(chassis.position.x > 1.0, "the assembly did not drive");
    assert!(
        max_chassis_height < 0.75 && min_chassis_height > 0.55,
        "the chassis jumped or bounced: {min_chassis_height}..{max_chassis_height}"
    );
    assert!(
        max_wheel_height < 0.45,
        "a wheel bounced: {max_wheel_height}"
    );
    assert!(
        min_wheel_height > 0.35,
        "a wheel fell through: {min_wheel_height}"
    );
    assert!(
        max_anchor_error < 0.02,
        "wheel anchors separated: {max_anchor_error}"
    );
    assert!(
        min_axle_alignment > 0.99,
        "a wheel axle tilted: {min_axle_alignment}"
    );
}
