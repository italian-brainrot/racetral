use racetral_physics::{
    Body, DeformationSettings, DeformationVariant, MeshData, Quat, Shape, SoftBody,
    SoftWheelSettings, Vec3, World,
};

const DT: f32 = 1.0 / 120.0;

fn max_radial_compression(body: &Body, tire: &SoftBody) -> f32 {
    let inverse_rotation = body.rotation.conjugate();
    tire.rest_particle_positions()
        .iter()
        .zip(tire.particle_positions().iter())
        .map(|(rest, current)| {
            let rest_local = inverse_rotation * (*rest - body.position);
            let current_local = inverse_rotation * (*current - body.position);
            let rest_radius = (rest_local.x * rest_local.x + rest_local.z * rest_local.z).sqrt();
            let current_radius =
                (current_local.x * current_local.x + current_local.z * current_local.z).sqrt();
            (rest_radius - current_radius).max(0.0)
        })
        .fold(0.0_f32, f32::max)
}

fn cylinder_mesh(segments: usize) -> MeshData {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for y in [-0.5, 0.5] {
        for i in 0..segments {
            let angle = std::f32::consts::TAU * i as f32 / segments as f32;
            vertices.push(Vec3::new(angle.cos(), y, angle.sin()));
        }
    }
    for i in 0..segments {
        let next = (i + 1) % segments;
        triangles.push([i as u32, next as u32, (segments + i) as u32]);
        triangles.push([next as u32, (segments + next) as u32, (segments + i) as u32]);
    }
    let bottom_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, -0.5, 0.0));
    let top_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, 0.5, 0.0));
    for i in 0..segments {
        let next = (i + 1) % segments;
        triangles.push([bottom_center, next as u32, i as u32]);
        triangles.push([top_center, (segments + i) as u32, (segments + next) as u32]);
    }
    MeshData {
        vertices,
        triangles,
    }
}

fn wheel_world(
    variant: DeformationVariant,
    friction: f32,
) -> (
    World,
    racetral_physics::BodyId,
    racetral_physics::SoftBodyId,
) {
    wheel_world_with_settings(variant, friction, SoftWheelSettings::default())
}

fn wheel_world_with_settings(
    variant: DeformationVariant,
    friction: f32,
    wheel_settings: SoftWheelSettings,
) -> (
    World,
    racetral_physics::BodyId,
    racetral_physics::SoftBodyId,
) {
    let mut world = World::default();
    world.max_substeps = 64;
    let mut floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(30.0, 0.5, 30.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    floor.friction = friction;
    world.spawn(floor).unwrap();
    let rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let position = Vec3::new(0.0, 1.5, 0.0);
    let mut carrier = Body::new(
        "wheel-core",
        Shape::Cylinder {
            radius: 0.5,
            half_height: 0.25,
        },
        position,
        rotation,
        20.0,
    )
    .unwrap();
    carrier.friction = 1.0;
    carrier.angular_velocity = Vec3::NEG_Z * 12.0;
    let carrier_id = world.spawn(carrier).unwrap();
    let settings = DeformationSettings {
        target_spacing: 0.5,
        max_particles: 256,
        iterations: 3,
        substeps: 1,
        stiffness: 0.5,
        damping: 0.1,
        collision_enabled: true,
        collision_vertex_limit: 4096,
    };
    let mut soft =
        SoftBody::from_mesh("tire", cylinder_mesh(32), position, rotation, settings).unwrap();
    soft.set_variant(variant);
    let soft_id = world.spawn_soft_body(soft).unwrap();
    let carrier = world.get(carrier_id).unwrap().clone();
    world
        .get_soft_mut(soft_id)
        .unwrap()
        .attach_wheel(&carrier, wheel_settings)
        .unwrap();
    (world, carrier_id, soft_id)
}

#[test]
fn zero_deflection_limit_keeps_the_tread_rigid() {
    let (mut world, carrier, soft) = wheel_world_with_settings(
        DeformationVariant::ParticleXpbd,
        1.0,
        SoftWheelSettings {
            max_deflection_ratio: 0.0,
            ..SoftWheelSettings::default()
        },
    );
    for _ in 0..120 {
        world.step(DT);
    }
    let body = world.get(carrier).unwrap();
    let tire = world.get_soft(soft).unwrap();
    let max_deviation = tire
        .rest_particle_positions()
        .iter()
        .zip(tire.particle_positions())
        .map(|(rest, current)| (current - rest).length())
        .fold(0.0_f32, f32::max);
    assert!(
        max_deviation < 0.002,
        "zero deflection allowed {max_deviation} units of tire deformation"
    );
    assert!(max_radial_compression(body, tire) < 0.002);
}

#[test]
fn attached_wheel_drops_and_rolls() {
    let (mut world, carrier, soft) = wheel_world(DeformationVariant::ParticleXpbd, 1.0);
    for _ in 0..240 {
        world.step(DT);
    }
    assert!(!world.get(carrier).unwrap().collision_enabled);
    let body = world.get(carrier).unwrap();
    let tire = world.get_soft(soft).unwrap();
    let max_radial_compression = max_radial_compression(body, tire);
    let inverse_rotation = body.rotation.conjugate();
    let render_positions = tire.render_positions();
    let mut max_render_compression: f32 = 0.0;
    for (index, current) in render_positions.iter().enumerate() {
        let rest_local = tire.source_mesh().vertices[index];
        let current_local = inverse_rotation * (*current - body.position);
        let rest_radius = (rest_local.x * rest_local.x + rest_local.z * rest_local.z).sqrt();
        let current_radius =
            (current_local.x * current_local.x + current_local.z * current_local.z).sqrt();
        max_render_compression = max_render_compression.max(rest_radius - current_radius);
    }
    assert!(
        (0.01..0.175).contains(&max_radial_compression),
        "expected a compressed but bounded tire, got {max_radial_compression}"
    );
    assert!(
        (max_render_compression - max_radial_compression).abs() < 0.001,
        "render bindings did not follow particle deformation: {max_render_compression} vs {max_radial_compression}"
    );
    assert!(render_positions.iter().all(|position| position.is_finite()));
    assert!(
        body.position.is_finite()
            && body.linear_velocity.is_finite()
            && body.angular_velocity.is_finite()
    );
    assert!(
        body.position.y > 0.35 && body.position.y < 0.65,
        "carrier height {}",
        body.position.y
    );
    assert!(
        body.position.x > 0.1,
        "wheel did not roll: {:?}",
        body.position
    );
    assert!(tire.particle_positions().iter().all(|p| p.is_finite()));
}

struct SoftVehicle {
    world: World,
    chassis: racetral_physics::BodyId,
    wheels: [racetral_physics::BodyId; 4],
    tires: [racetral_physics::SoftBodyId; 4],
    anchors: [Vec3; 4],
}

fn soft_vehicle() -> SoftVehicle {
    soft_vehicle_with_configuration(500.0, 12.0, 2000.0, 0.35)
}

fn soft_vehicle_with_configuration(
    chassis_mass: f32,
    wheel_mass: f32,
    contact_stiffness: f32,
    max_deflection_ratio: f32,
) -> SoftVehicle {
    soft_vehicle_with_configuration_and_variant(
        chassis_mass,
        wheel_mass,
        contact_stiffness,
        max_deflection_ratio,
        DeformationVariant::ParticleXpbd,
    )
}

fn soft_vehicle_with_configuration_and_variant(
    chassis_mass: f32,
    wheel_mass: f32,
    contact_stiffness: f32,
    max_deflection_ratio: f32,
    variant: DeformationVariant,
) -> SoftVehicle {
    let mut world = World::default();
    world.max_substeps = 64;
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
    let chassis_position = Vec3::new(0.0, 0.65, 0.0);
    let mut chassis = Body::new(
        "chassis",
        Shape::Box {
            half_extents: Vec3::new(1.1, 0.1, 0.55),
        },
        chassis_position,
        Quat::IDENTITY,
        chassis_mass,
    )
    .unwrap();
    chassis.friction = 0.8;
    let chassis = world.spawn(chassis).unwrap();
    let positions = [
        Vec3::new(-0.75, 0.4, -0.85),
        Vec3::new(-0.75, 0.4, 0.85),
        Vec3::new(0.75, 0.4, -0.85),
        Vec3::new(0.75, 0.4, 0.85),
    ];
    let rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let mut wheels = [racetral_physics::BodyId::INVALID; 4];
    let mut tires = [racetral_physics::SoftBodyId(0); 4];
    let mut anchors = [Vec3::ZERO; 4];
    for (index, position) in positions.into_iter().enumerate() {
        let mut carrier = Body::new(
            format!("wheel-{index}"),
            Shape::Cylinder {
                radius: 0.4,
                half_height: 0.15,
            },
            position,
            rotation,
            wheel_mass,
        )
        .unwrap();
        carrier.friction = 1.0;
        wheels[index] = world.spawn(carrier).unwrap();
        anchors[index] = position - chassis_position;
        world
            .add_revolute_joint(
                chassis,
                wheels[index],
                anchors[index],
                Vec3::ZERO,
                Vec3::Z,
                Vec3::Y,
            )
            .unwrap();
        let settings = DeformationSettings {
            target_spacing: 0.4,
            max_particles: 256,
            iterations: 3,
            substeps: 1,
            stiffness: 0.5,
            damping: 0.1,
            collision_enabled: true,
            collision_vertex_limit: 4096,
        };
        let mut tire = SoftBody::from_mesh(
            format!("tire-{index}"),
            cylinder_mesh(32),
            position,
            rotation,
            settings,
        )
        .unwrap();
        tire.set_variant(variant);
        tires[index] = world.spawn_soft_body(tire).unwrap();
        let carrier = world.get(wheels[index]).unwrap().clone();
        world
            .get_soft_mut(tires[index])
            .unwrap()
            .attach_wheel(
                &carrier,
                SoftWheelSettings {
                    contact_stiffness,
                    max_deflection_ratio,
                    ..SoftWheelSettings::default()
                },
            )
            .unwrap();
    }
    SoftVehicle {
        world,
        chassis,
        wheels,
        tires,
        anchors,
    }
}

#[test]
fn attached_wheel_pushes_a_dynamic_obstacle() {
    let (mut world, carrier, _soft) = wheel_world(DeformationVariant::ParticleXpbd, 1.0);
    let floor_id = world.bodies().find(|body| body.name == "floor").unwrap().id;
    world.remove(floor_id);
    let obstacle = Body::new(
        "dynamic-floor",
        Shape::Box {
            half_extents: Vec3::new(30.0, 0.5, 30.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
        20.0,
    )
    .unwrap();
    let obstacle_id = world.spawn(obstacle).unwrap();
    world.gravity = Vec3::ZERO;
    let carrier_body = world.get_mut(carrier).unwrap();
    carrier_body.angular_velocity = Vec3::ZERO;
    carrier_body.linear_velocity = Vec3::NEG_Y * 2.0;

    let mut saw_contact = false;
    let mut min_obstacle_vy = 0.0_f32;
    let mut max_carrier_vy = f32::NEG_INFINITY;
    for _ in 0..180 {
        world.step(DT);
        let obstacle_body = world.get(obstacle_id).unwrap();
        let carrier_body = world.get(carrier).unwrap();
        min_obstacle_vy = min_obstacle_vy.min(obstacle_body.linear_velocity.y);
        max_carrier_vy = max_carrier_vy.max(carrier_body.linear_velocity.y);
        if world.soft_body_contacts > 0 {
            saw_contact = true;
            assert!(
                obstacle_body.linear_velocity.y < -1.0e-5,
                "dynamic obstacle did not receive the downward reaction: {:?}",
                obstacle_body.linear_velocity
            );
            assert!(
                carrier_body.linear_velocity.y > -2.0,
                "carrier did not receive the opposing impulse: {:?}",
                carrier_body.linear_velocity
            );
        }
    }
    assert!(saw_contact, "wheel never contacted the dynamic obstacle");
    assert!(min_obstacle_vy < -1.0e-5);
    assert!(max_carrier_vy > -2.0);
}

#[test]
fn soft_rear_wheel_torque_drives_without_bouncing() {
    let mut vehicle = soft_vehicle();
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
            let expected = chassis.position + chassis.rotation * vehicle.anchors[index];
            max_anchor_error = max_anchor_error.max((wheel.position - expected).length());
            let chassis_axle = chassis.rotation * Vec3::Z;
            let wheel_axle = wheel.rotation * Vec3::Y;
            min_axle_alignment = min_axle_alignment.min(chassis_axle.dot(wheel_axle));
        }
        if tick == 30 {
            for wheel_id in [vehicle.wheels[0], vehicle.wheels[1]] {
                let wheel = vehicle.world.get(wheel_id).unwrap();
                let slip_x = wheel.linear_velocity.x + wheel.angular_velocity.z * 0.4;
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
    }
    let chassis = vehicle.world.get(vehicle.chassis).unwrap();
    assert!(
        chassis.position.x > 1.0,
        "soft assembly did not drive: {:?}",
        chassis.position
    );
    assert!(
        max_chassis_height < 0.75 && min_chassis_height > 0.45,
        "chassis jumped or fell: {min_chassis_height}..{max_chassis_height}"
    );
    assert!(
        max_wheel_height < 0.55 && min_wheel_height > 0.20,
        "wheel bounced or fell through: {min_wheel_height}..{max_wheel_height}"
    );
    assert!(
        max_anchor_error < 0.05,
        "wheel anchors separated: {max_anchor_error}"
    );
    assert!(
        min_axle_alignment > 0.95,
        "wheel axle tilted: {min_axle_alignment}"
    );
    for tire in vehicle.tires {
        let tire = vehicle.world.get_soft(tire).unwrap();
        assert!(tire.particle_positions().iter().all(|p| p.is_finite()));
    }
}

#[test]
fn slippery_huge_torque_remains_finite_and_bounded() {
    let (mut world, carrier, soft) = wheel_world(DeformationVariant::ParticleXpbd, 0.02);
    world.get_mut(carrier).unwrap().angular_velocity = Vec3::ZERO;
    let mut min_height = f32::INFINITY;
    let mut max_height = f32::NEG_INFINITY;
    let mut landed = false;
    for _ in 0..240 {
        world.apply_torque(carrier, Vec3::NEG_Z * 10_000.0).unwrap();
        world.step(DT);
        let body = world.get(carrier).unwrap();
        assert!(
            body.position.is_finite()
                && body.linear_velocity.is_finite()
                && body.angular_velocity.is_finite()
        );
        if body.position.y < 0.8 {
            landed = true;
        }
        if landed {
            min_height = min_height.min(body.position.y);
            max_height = max_height.max(body.position.y);
        }
    }
    let body = world.get(carrier).unwrap();
    let tire = world.get_soft(soft).unwrap();
    assert!(
        landed && min_height > 0.15 && max_height < 0.8,
        "wheel collapsed or launched after landing: {min_height}..{max_height}"
    );
    assert!(
        body.angular_velocity.z < -20.0,
        "wheel did not spin up: {:?}",
        body.angular_velocity
    );
    let slip = body.linear_velocity.x + body.angular_velocity.z * 0.5;
    assert!(slip < -5.0, "surface is not slipping: slip={slip}");
    assert!(tire.particle_positions().iter().all(|p| p.is_finite()));
}

#[test]
fn super_heavy_vehicle_compresses_and_drives() {
    let mut vehicle = soft_vehicle_with_configuration(2500.0, 50.0, 2000.0, 0.55);
    let mut max_compression: f32 = 0.0;
    let mut min_chassis_height = f32::INFINITY;
    let mut max_chassis_height = f32::NEG_INFINITY;
    let mut min_wheel_height = f32::INFINITY;
    let mut max_wheel_height = f32::NEG_INFINITY;
    let mut max_anchor_error: f32 = 0.0;
    let mut min_axle_alignment = 1.0_f32;
    for tick in 0..360 {
        if tick < 180 {
            for wheel in [vehicle.wheels[0], vehicle.wheels[1]] {
                vehicle
                    .world
                    .apply_torque(wheel, Vec3::NEG_Z * 2_000.0)
                    .unwrap();
                vehicle
                    .world
                    .apply_torque(vehicle.chassis, Vec3::Z * 2_000.0)
                    .unwrap();
            }
        }
        vehicle.world.step(DT);
        let chassis = vehicle.world.get(vehicle.chassis).unwrap();
        assert!(chassis.position.is_finite() && chassis.linear_velocity.is_finite());
        min_chassis_height = min_chassis_height.min(chassis.position.y);
        max_chassis_height = max_chassis_height.max(chassis.position.y);
        for (index, (wheel, tire)) in vehicle.wheels.into_iter().zip(vehicle.tires).enumerate() {
            let body = vehicle.world.get(wheel).unwrap();
            let tire = vehicle.world.get_soft(tire).unwrap();
            assert!(body.position.is_finite() && body.angular_velocity.is_finite());
            min_wheel_height = min_wheel_height.min(body.position.y);
            max_wheel_height = max_wheel_height.max(body.position.y);
            max_compression = max_compression.max(max_radial_compression(body, tire));
            let expected = chassis.position + chassis.rotation * vehicle.anchors[index];
            max_anchor_error = max_anchor_error.max((body.position - expected).length());
            let alignment = (chassis.rotation * Vec3::Z).dot(body.rotation * Vec3::Y);
            min_axle_alignment = min_axle_alignment.min(alignment);
        }
    }
    let chassis = vehicle.world.get(vehicle.chassis).unwrap();
    assert!(
        chassis.position.x > 1.0,
        "heavy vehicle did not drive: {:?}",
        chassis.position
    );
    assert!(
        max_compression > 0.12 && max_compression < 0.24,
        "expected roughly half-radius compression, got {max_compression}"
    );
    assert!(
        min_chassis_height > 0.20 && max_chassis_height < 0.85,
        "heavy chassis unstable: {min_chassis_height}..{max_chassis_height}"
    );
    assert!(
        min_wheel_height > 0.10 && max_wheel_height < 0.65,
        "heavy wheels bounced or fell: {min_wheel_height}..{max_wheel_height}"
    );
    assert!(
        max_anchor_error < 0.05,
        "heavy wheel anchors separated: {max_anchor_error}"
    );
    assert!(
        min_axle_alignment > 0.95,
        "heavy wheel axle tilted: {min_axle_alignment}"
    );
}

#[test]
fn every_variant_rolls_and_drives_a_car() {
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let (mut world, carrier, soft) = wheel_world(variant, 1.0);
        for _ in 0..180 {
            world.step(DT);
        }
        let body = world.get(carrier).unwrap();
        assert!(
            body.position.is_finite()
                && body.linear_velocity.is_finite()
                && body.angular_velocity.is_finite()
        );
        assert!(
            body.position.y > 0.30 && body.position.y < 0.65,
            "{variant:?} wheel height {}",
            body.position.y
        );
        assert!(body.position.x > 0.1, "{variant:?} wheel did not roll");
        assert!(
            world
                .get_soft(soft)
                .unwrap()
                .particle_positions()
                .iter()
                .all(|p| p.is_finite())
        );

        let mut vehicle =
            soft_vehicle_with_configuration_and_variant(500.0, 12.0, 2000.0, 0.35, variant);
        for tick in 0..180 {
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
        }
        let chassis = vehicle.world.get(vehicle.chassis).unwrap();
        assert!(
            chassis.position.x > 1.0,
            "{variant:?} soft car did not drive: {:?}",
            chassis.position
        );
        assert!(chassis.position.is_finite() && chassis.linear_velocity.is_finite());
        assert!(
            (0.45..0.75).contains(&chassis.position.y),
            "{variant:?} chassis height {}",
            chassis.position.y
        );
        let mut max_anchor_error: f32 = 0.0;
        let mut min_axle_alignment = 1.0_f32;
        for (index, wheel_id) in vehicle.wheels.iter().copied().enumerate() {
            let wheel = vehicle.world.get(wheel_id).unwrap();
            assert!(wheel.position.is_finite() && wheel.angular_velocity.is_finite());
            assert!(
                (0.20..0.55).contains(&wheel.position.y),
                "{variant:?} wheel height {}",
                wheel.position.y
            );
            let expected = chassis.position + chassis.rotation * vehicle.anchors[index];
            max_anchor_error = max_anchor_error.max((wheel.position - expected).length());
            let alignment = (chassis.rotation * Vec3::Z).dot(wheel.rotation * Vec3::Y);
            min_axle_alignment = min_axle_alignment.min(alignment);
        }
        assert!(
            max_anchor_error < 0.05,
            "{variant:?} wheel anchors separated: {max_anchor_error}"
        );
        assert!(
            min_axle_alignment > 0.95,
            "{variant:?} wheel axle tilted: {min_axle_alignment}"
        );
    }
}

#[test]
fn every_variant_survives_slippery_huge_torque() {
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let (mut world, carrier, soft) = wheel_world(variant, 0.02);
        world.get_mut(carrier).unwrap().angular_velocity = Vec3::ZERO;
        let mut landed = false;
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        for _ in 0..180 {
            world.apply_torque(carrier, Vec3::NEG_Z * 10_000.0).unwrap();
            world.step(DT);
            let body = world.get(carrier).unwrap();
            assert!(
                body.position.is_finite()
                    && body.linear_velocity.is_finite()
                    && body.angular_velocity.is_finite()
            );
            if body.position.y < 0.8 {
                landed = true;
            }
            if landed {
                min_height = min_height.min(body.position.y);
                max_height = max_height.max(body.position.y);
            }
        }
        let body = world.get(carrier).unwrap();
        assert!(
            landed && min_height > 0.15 && max_height < 0.8,
            "{variant:?} unstable drag heights {min_height}..{max_height}"
        );
        assert!(
            body.angular_velocity.z < -20.0,
            "{variant:?} did not spin up"
        );
        assert!(
            world
                .get_soft(soft)
                .unwrap()
                .particle_positions()
                .iter()
                .all(|p| p.is_finite())
        );
    }
}
