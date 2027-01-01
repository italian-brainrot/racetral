use std::{collections::HashMap, time::Instant};

use racetral_physics::{
    Body, DeformationSettings, DeformationVariant, MeshData, Quat, Shape, SoftBody, SoftBodyStats,
    Vec3, World,
};

fn cube_mesh() -> MeshData {
    MeshData {
        vertices: vec![
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
        ],
        triangles: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    }
}

fn subdivide(mesh: &MeshData, levels: usize) -> MeshData {
    let mut result = mesh.clone();
    for _ in 0..levels {
        fn midpoint(
            a: u32,
            b: u32,
            vertices: &mut Vec<Vec3>,
            cache: &mut HashMap<(u32, u32), u32>,
        ) -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(index) = cache.get(&key) {
                return *index;
            }
            let pa = vertices[a as usize];
            let pb = vertices[b as usize];
            let index = vertices.len() as u32;
            vertices.push((pa + pb) * 0.5);
            cache.insert(key, index);
            index
        }

        let mut vertices = result.vertices.clone();
        let mut triangles = Vec::new();
        let mut midpoints = HashMap::new();
        for &triangle in &result.triangles {
            let a = triangle[0];
            let b = triangle[1];
            let c = triangle[2];
            let ab = midpoint(a, b, &mut vertices, &mut midpoints);
            let bc = midpoint(b, c, &mut vertices, &mut midpoints);
            let ca = midpoint(c, a, &mut vertices, &mut midpoints);
            triangles.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        result = MeshData {
            vertices,
            triangles,
        };
    }
    result
}

fn plane_mesh(grid: usize) -> MeshData {
    let mut vertices = Vec::new();
    for z in 0..=grid {
        for x in 0..=grid {
            vertices.push(Vec3::new(
                x as f32 / grid as f32 * 2.0 - 1.0,
                0.0,
                z as f32 / grid as f32 * 2.0 - 1.0,
            ));
        }
    }
    let mut triangles = Vec::new();
    for z in 0..grid {
        for x in 0..grid {
            let a = (z * (grid + 1) + x) as u32;
            let b = a + 1;
            let c = a + (grid + 1) as u32;
            let d = c + 1;
            triangles.extend([[a, c, b], [b, c, d]]);
        }
    }
    MeshData {
        vertices,
        triangles,
    }
}

fn closed_cube_grid(grid: usize) -> MeshData {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for face in 0..6 {
        let (center, du, dv) = match face {
            0 => (Vec3::X, -Vec3::Z, Vec3::Y),
            1 => (-Vec3::X, Vec3::Z, Vec3::Y),
            2 => (Vec3::Y, Vec3::X, -Vec3::Z),
            3 => (-Vec3::Y, Vec3::X, Vec3::Z),
            4 => (Vec3::Z, Vec3::X, Vec3::Y),
            _ => (-Vec3::Z, -Vec3::X, Vec3::Y),
        };
        let base = vertices.len() as u32;
        for v in 0..=grid {
            for u in 0..=grid {
                let u = u as f32 / grid as f32 * 2.0 - 1.0;
                let v = v as f32 / grid as f32 * 2.0 - 1.0;
                vertices.push(center + du * u + dv * v);
            }
        }
        for v in 0..grid {
            for u in 0..grid {
                let a = base + (v * (grid + 1) + u) as u32;
                let b = a + 1;
                let c = a + (grid + 1) as u32;
                let d = c + 1;
                triangles.extend([[a, b, c], [b, d, c]]);
            }
        }
    }
    MeshData {
        vertices,
        triangles,
    }
}

fn duplicated_vertices(mesh: &MeshData) -> MeshData {
    let mut result = MeshData {
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    for &triangle in &mesh.triangles {
        let base = result.vertices.len() as u32;
        for index in triangle {
            result.vertices.push(mesh.vertices[index as usize]);
        }
        result.triangles.push([base, base + 1, base + 2]);
    }
    result
}

fn settings(spacing: f32) -> DeformationSettings {
    DeformationSettings {
        target_spacing: spacing,
        max_particles: 512,
        iterations: 4,
        substeps: 2,
        ..DeformationSettings::default()
    }
}

fn sorted_positions(mut positions: Vec<Vec3>) -> Vec<Vec3> {
    positions.sort_by(|a, b| {
        a.x.total_cmp(&b.x)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.z.total_cmp(&b.z))
    });
    positions
}

fn assert_finite_body(body: &SoftBody) {
    assert!(body.particle_positions().iter().all(|p| p.is_finite()));
    assert!(body.render_positions().iter().all(|p| p.is_finite()));
    let collision = body.current_collision_mesh();
    assert!(collision.vertices.iter().all(|p| p.is_finite()));
    collision.validate().unwrap();
    assert!(body.max_displacement().is_finite());
}

#[test]
fn validation_and_rest_bindings_are_consistent() {
    let mut invalid = cube_mesh();
    invalid.triangles[0][0] = 100;
    assert!(
        SoftBody::from_mesh(
            "invalid",
            invalid,
            Vec3::ZERO,
            Quat::IDENTITY,
            settings(0.5),
        )
        .is_err()
    );

    let position = Vec3::new(2.0, 3.0, 4.0);
    let rotation = Quat::from_rotation_z(0.3);
    let mesh = cube_mesh();
    let mut body =
        SoftBody::from_mesh("cube", mesh.clone(), position, rotation, settings(0.5)).unwrap();
    assert!(body.particle_count() > 0);
    assert!(body.particle_count() <= body.settings.max_particles);
    assert_eq!(body.bindings.len(), mesh.vertices.len());
    for binding in &body.bindings {
        assert!((1..=4).contains(&binding.count));
        let sum: f32 = binding.active().map(|(_, weight)| weight).sum();
        assert!((sum - 1.0).abs() < 1.0e-4);
        assert!(
            binding
                .active()
                .all(|(index, _)| index < body.particle_count())
        );
    }
    let expected: Vec<Vec3> = mesh
        .vertices
        .iter()
        .map(|vertex| position + rotation * *vertex)
        .collect();
    for (actual, expected) in body.render_positions().iter().zip(expected) {
        assert!(
            (actual - expected).length() < 2.0e-3,
            "{actual} != {expected}"
        );
    }
    assert_eq!(body.current_collision_mesh().triangles, mesh.triangles);

    body.apply_radial_displacement(Vec3::ZERO, 100.0, Vec3::Y, 1.0);
    assert!(body.max_displacement() > 0.0);
    body.reset();
    for (actual, expected) in body.render_positions().iter().zip(
        mesh.vertices
            .iter()
            .map(|vertex| position + rotation * *vertex),
    ) {
        assert!((actual - expected).length() < 2.0e-3);
    }
}

#[test]
fn automatic_layout_is_independent_of_source_tessellation() {
    let coarse = SoftBody::from_mesh(
        "coarse",
        cube_mesh(),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let fine = SoftBody::from_mesh(
        "fine",
        subdivide(&cube_mesh(), 2),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let duplicated = SoftBody::from_mesh(
        "duplicated",
        duplicated_vertices(&cube_mesh()),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    assert_eq!(coarse.particle_count(), fine.particle_count());
    assert_eq!(coarse.particle_count(), duplicated.particle_count());
    let coarse_positions = sorted_positions(coarse.particle_positions());
    let fine_positions = sorted_positions(fine.particle_positions());
    let duplicated_positions = sorted_positions(duplicated.particle_positions());
    for ((a, b), c) in coarse_positions
        .iter()
        .zip(fine_positions.iter())
        .zip(duplicated_positions.iter())
    {
        assert!((a - b).length() < 3.0e-4, "{a} != {b}");
        assert!((a - c).length() < 3.0e-4, "{a} != {c}");
    }

    let plane_counts: Vec<usize> = [1, 2, 4, 8]
        .into_iter()
        .map(|grid| {
            SoftBody::from_mesh(
                "plane",
                plane_mesh(grid),
                Vec3::ZERO,
                Quat::IDENTITY,
                settings(0.5),
            )
            .unwrap()
            .particle_count()
        })
        .collect();
    assert!(plane_counts.windows(2).all(|pair| pair[0] == pair[1]));

    let triangle = MeshData {
        vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
        triangles: vec![[0, 1, 2]],
    };
    for spacing in [2.0, 10.0] {
        let coarse = SoftBody::from_mesh(
            "coarse triangle",
            triangle.clone(),
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                max_particles: 64,
                ..settings(spacing)
            },
        )
        .unwrap();
        let fine = SoftBody::from_mesh(
            "fine triangle",
            subdivide(&triangle, 2),
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                max_particles: 64,
                ..settings(spacing)
            },
        )
        .unwrap();
        assert_eq!(coarse.particle_count(), fine.particle_count());
        let coarse_positions = sorted_positions(coarse.particle_positions());
        let fine_positions = sorted_positions(fine.particle_positions());
        for (a, b) in coarse_positions.iter().zip(fine_positions.iter()) {
            assert!((a - b).length() < 3.0e-4);
        }
    }

    let capped = SoftBody::from_mesh(
        "capped",
        cube_mesh(),
        Vec3::ZERO,
        Quat::IDENTITY,
        DeformationSettings {
            max_particles: 16,
            ..settings(0.25)
        },
    )
    .unwrap();
    assert!(capped.particle_count() <= 16);
}

#[test]
fn all_variants_survive_exact_flattening_without_nonfinite_values() {
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "flatten",
            cube_mesh(),
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                collision_enabled: false,
                ..settings(0.5)
            },
        )
        .unwrap()
        .with_variant(variant);
        let rest = body.rest_particle_positions();
        for point in rest {
            body.apply_radial_displacement(point, 0.001, Vec3::new(0.0, -point.y, 0.0), 1.0);
        }
        let (minimum, maximum) = body.current_aabb();
        assert!(
            maximum.y - minimum.y < 1.0e-3,
            "{variant:?} did not flatten"
        );
        for _ in 0..3 {
            let stats = body.step(1.0 / 60.0, Vec3::ZERO, &[]);
            assert!(stats.max_constraint_error.is_finite());
            assert_finite_body(&body);
        }
    }

    // An open, exactly planar asset uses the same finite-state path without
    // manufacturing an interior volume.
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "plane",
            plane_mesh(2),
            Vec3::ZERO,
            Quat::IDENTITY,
            settings(0.5),
        )
        .unwrap()
        .with_variant(variant);
        body.apply_radial_displacement(Vec3::ZERO, 4.0, Vec3::Y, 1.0);
        body.step(1.0 / 60.0, Vec3::ZERO, &[]);
        assert_finite_body(&body);
    }
}

#[test]
fn disconnected_components_and_zero_thickness_inputs_are_supported() {
    let cube = cube_mesh();
    let mut disconnected = MeshData {
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    for offset in [Vec3::new(-3.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0)] {
        let base = disconnected.vertices.len() as u32;
        disconnected
            .vertices
            .extend(cube.vertices.iter().map(|vertex| *vertex + offset));
        disconnected.triangles.extend(
            cube.triangles
                .iter()
                .map(|triangle| [triangle[0] + base, triangle[1] + base, triangle[2] + base]),
        );
    }
    let mut body = SoftBody::from_mesh(
        "disconnected",
        disconnected.clone(),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(1.0),
    )
    .unwrap();
    assert!(body.particle_count() >= 40);
    let positions = body.particle_positions();
    for center in [Vec3::new(-3.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0)] {
        assert!(
            positions
                .iter()
                .any(|position| (*position - center).length() < 0.1)
        );
    }

    let before_local_crush = body.render_positions();
    body.apply_radial_displacement(Vec3::new(-3.0, 0.0, 0.0), 1.5, Vec3::Y * 0.5, 1.0);
    let after_local_crush = body.render_positions();
    for (index, vertex) in disconnected.vertices.iter().enumerate() {
        if vertex.x > 0.0 {
            assert!(
                (after_local_crush[index] - before_local_crush[index]).length() < 1.0e-4,
                "unrelated component moved at vertex {index}: {:?} -> {:?}",
                before_local_crush[index],
                after_local_crush[index]
            );
        }
    }

    let mut flat = cube;
    for vertex in &mut flat.vertices {
        vertex.y = 0.0;
    }
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "flat input",
            flat.clone(),
            Vec3::ZERO,
            Quat::IDENTITY,
            settings(0.5),
        )
        .unwrap()
        .with_variant(variant);
        body.step(1.0 / 60.0, Vec3::ZERO, &[]);
        assert_finite_body(&body);
    }
}

#[test]
fn floor_containment_and_contact_response_work_for_all_variants() {
    let floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();

    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "falling cube",
            cube_mesh(),
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            settings(0.5),
        )
        .unwrap()
        .with_variant(variant);
        let mut total_contacts = 0;
        for step in 0..120 {
            let stats = body.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[&floor]);
            total_contacts += stats.contacts;
            if step % 10 == 0 {
                let (minimum, _) = body.current_aabb();
                assert!(
                    minimum.y >= -0.01,
                    "{variant:?} penetrated floor: {minimum}"
                );
            }
            assert_finite_body(&body);
        }
        assert!(total_contacts > 0, "{variant:?} never contacted the floor");
        let (minimum, _) = body.current_aabb();
        assert!(
            minimum.y >= -0.01,
            "{variant:?} final penetration: {minimum}"
        );
        assert!(
            body.particle_positions()
                .iter()
                .all(|position| position.y >= -0.02)
        );
    }
}

#[test]
fn authored_crush_recovery_does_not_launch_from_the_floor() {
    let floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "authored crush",
            cube_mesh(),
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            DeformationSettings {
                target_spacing: 0.4,
                max_particles: 768,
                iterations: 4,
                substeps: 2,
                stiffness: 0.35,
                damping: 0.08,
                collision_enabled: true,
                ..DeformationSettings::default()
            },
        )
        .unwrap()
        .with_variant(variant);
        for _ in 0..3 {
            body.step(1.0 / 60.0, Vec3::ZERO, &[&floor]);
        }
        body.apply_radial_displacement(
            Vec3::new(0.0, 1.0, 0.0),
            3.2,
            Vec3::new(0.0, -0.65, 0.0),
            1.0,
        );
        for _ in 0..45 {
            body.step(1.0 / 60.0, Vec3::ZERO, &[&floor]);
            assert_finite_body(&body);
        }
        let (minimum, maximum) = body.current_aabb();
        assert!(
            minimum.y >= -0.02,
            "{variant:?} penetrated the floor after authored crush: {minimum:?}"
        );
        assert!(
            maximum.y < 3.0,
            "{variant:?} launched during authored crush recovery: {maximum:?}"
        );
    }
}

#[test]
fn non_aligned_spacing_floor_contact_is_stable() {
    let floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "non-aligned",
            cube_mesh(),
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            settings(0.3),
        )
        .unwrap()
        .with_variant(variant);
        for _ in 0..90 {
            body.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[&floor]);
            assert_finite_body(&body);
        }
        let (minimum, _) = body.current_aabb();
        assert!(minimum.y >= -0.02, "{variant:?} penetrated: {minimum}");
    }
}

#[test]
fn high_speed_skin_contact_does_not_tunnel() {
    let floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "high speed",
            cube_mesh(),
            Vec3::new(0.0, 1.00001, 0.0),
            Quat::IDENTITY,
            DeformationSettings {
                substeps: 1,
                ..settings(0.5)
            },
        )
        .unwrap()
        .with_variant(variant);
        body.step(1.0, Vec3::new(0.0, -100.0, 0.0), &[&floor]);
        assert_finite_body(&body);
        let (minimum, _) = body.current_aabb();
        assert!(minimum.y >= -0.05, "{variant:?} tunnelled: {minimum}");
    }
}

#[test]
fn invalid_time_and_degenerate_mesh_are_safe() {
    let mut body = SoftBody::from_mesh(
        "safe",
        cube_mesh(),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    assert_eq!(
        body.step(f32::NAN, Vec3::ZERO, &[]),
        SoftBodyStats::default()
    );
    assert_eq!(
        body.step(1.0 / 60.0, Vec3::NAN, &[]),
        SoftBodyStats::default()
    );
    body.settings.stiffness = f32::NAN;
    body.settings.damping = f32::NAN;
    body.step(1.0 / 60.0, Vec3::ZERO, &[]);
    assert_finite_body(&body);

    let degenerate = MeshData {
        vertices: vec![Vec3::ZERO; 3],
        triangles: vec![[0, 1, 2]],
    };
    let mut body = SoftBody::from_mesh(
        "degenerate",
        degenerate,
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    body.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[]);
    assert_finite_body(&body);
}

#[test]
fn dynamic_and_curved_rigid_contacts_remain_finite() {
    let mut moving_floor = Body::new(
        "moving floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
        1.0,
    )
    .unwrap();
    moving_floor.linear_velocity = Vec3::X * 2.0;
    moving_floor.friction = 0.8;
    let mut sheet = SoftBody::from_mesh(
        "sheet",
        plane_mesh(1),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap()
    .with_variant(DeformationVariant::ParticleXpbd);
    let stats = sheet.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[&moving_floor]);
    assert!(stats.contacts > 0);
    assert_finite_body(&sheet);

    for shape in [
        Shape::Sphere { radius: 0.75 },
        Shape::Capsule {
            radius: 0.5,
            half_height: 0.75,
        },
        Shape::Cylinder {
            radius: 0.5,
            half_height: 0.75,
        },
    ] {
        let obstacle = Body::static_body("obstacle", shape, Vec3::ZERO, Quat::IDENTITY).unwrap();
        let mut body = SoftBody::from_mesh(
            "overlap",
            plane_mesh(1),
            Vec3::ZERO,
            Quat::IDENTITY,
            settings(0.5),
        )
        .unwrap();
        body.step(1.0 / 60.0, Vec3::ZERO, &[&obstacle]);
        assert_finite_body(&body);
    }
}

#[test]
fn affine_binding_deformation_preserves_source_vertices() {
    for mesh in [
        cube_mesh(),
        subdivide(&cube_mesh(), 2),
        closed_cube_grid(8),
        plane_mesh(2),
        plane_mesh(8),
    ] {
        let mut body = SoftBody::from_mesh(
            "affine bindings",
            mesh.clone(),
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                collision_enabled: false,
                ..settings(0.5)
            },
        )
        .unwrap();
        let transform = |point: Vec3| {
            Vec3::new(
                point.x * 1.5 + 0.2,
                point.y * 0.5 - 0.1,
                point.z * 0.75 + 0.4,
            )
        };
        for point in body.rest_particle_positions() {
            let target = transform(point);
            body.apply_radial_displacement(point, 0.001, target - point, 1.0);
        }
        for (actual, source) in body.render_positions().iter().zip(mesh.vertices.iter()) {
            let error = (actual - transform(*source)).length();
            assert!(error < 2.0e-3, "affine binding error: {error}");
        }
    }
}

#[test]
fn collision_lod_is_complete_and_render_mesh_is_preserved() {
    let mesh = closed_cube_grid(8);
    let mut body = SoftBody::from_mesh(
        "collision limit",
        mesh.clone(),
        Vec3::ZERO,
        Quat::IDENTITY,
        DeformationSettings {
            collision_vertex_limit: 32,
            ..settings(0.5)
        },
    )
    .unwrap();
    let collision = body.current_collision_mesh();
    assert!(collision.vertices.len() <= 32);
    assert!(!collision.triangles.is_empty());
    collision.validate().unwrap();
    assert_eq!(body.render_positions().len(), mesh.vertices.len());
    assert_eq!(body.current_render_mesh().triangles, mesh.triangles);
    let lod = body.current_collision_mesh();
    body.set_collision_vertex_limit(0);
    assert_eq!(body.collision_vertex_limit(), 0);
    assert_eq!(body.current_collision_mesh(), lod);
    body.set_collision_vertex_limit(32);
    assert_eq!(body.collision_vertex_limit(), 32);
    assert!(body.current_collision_mesh().vertices.len() <= 32);
    body.set_collision_vertex_limit(1);
    assert!(body.current_collision_mesh().vertices.len() <= 1);
    body.current_collision_mesh().validate().unwrap();
    assert_finite_body(&body);
}

#[test]
fn cloned_prototypes_preserve_transformed_constraints_and_state() {
    let mesh = cube_mesh();
    let prototype = SoftBody::from_mesh(
        "prototype",
        mesh.clone(),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap()
    .with_variant(DeformationVariant::ShapeMatching);
    let position = Vec3::new(5.0, 2.0, -3.0);
    let rotation = Quat::from_rotation_y(0.4);
    let mut instance = prototype.clone_with_transform("instance", position, rotation);
    for (actual, expected) in instance.render_positions().iter().zip(
        mesh.vertices
            .iter()
            .map(|vertex| position + rotation * *vertex),
    ) {
        assert!(
            (actual - expected).length() < 3.0e-3,
            "{actual} != {expected}"
        );
    }
    for _ in 0..10 {
        instance.step(1.0 / 60.0, Vec3::ZERO, &[]);
    }
    assert_finite_body(&instance);
    assert!(instance.max_displacement() < 2.0);
    instance.apply_affine_scale(Vec3::ZERO, Vec3::new(1.0, 0.1, 1.0));
    assert_eq!(prototype.max_displacement(), 0.0);
}

#[test]
fn external_flattening_updates_collision_mesh_without_tunnelling() {
    let floor = Body::static_body(
        "floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    for variant in [
        DeformationVariant::VbdMesh,
        DeformationVariant::ParticleXpbd,
        DeformationVariant::ShapeMatching,
    ] {
        let mut body = SoftBody::from_mesh(
            "external flatten",
            cube_mesh(),
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            DeformationSettings {
                stiffness: 0.0,
                ..settings(0.5)
            },
        )
        .unwrap()
        .with_variant(variant);
        body.apply_affine_scale(Vec3::ZERO, Vec3::new(1.0, 0.02, 1.0));
        for _ in 0..4 {
            body.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[&floor]);
        }
        let (minimum, maximum) = body.current_aabb();
        assert!(minimum.y >= -0.02, "{variant:?}: {minimum}");
        assert!(maximum.y - minimum.y < 0.15, "{variant:?}: {maximum:?}");
        let collision = body.current_collision_mesh();
        assert!(collision.vertices.iter().all(|vertex| vertex.is_finite()));
        assert!(collision.vertices.iter().all(|vertex| vertex.y >= -0.02));
        assert_finite_body(&body);
    }
}

#[test]
fn soft_soft_contact_is_finite_and_separates_particles() {
    let mut a = SoftBody::from_mesh(
        "a",
        cube_mesh(),
        Vec3::new(-0.25, 0.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let mut b = SoftBody::from_mesh(
        "b",
        cube_mesh(),
        Vec3::new(0.25, 0.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let contacts = a.resolve_soft_collision(&mut b);
    assert!(contacts > 0);
    assert_finite_body(&a);
    assert_finite_body(&b);
}

#[test]
fn rank_deficient_rest_layout_is_stable() {
    for mesh in [cube_mesh(), plane_mesh(2)] {
        let mut body = SoftBody::from_mesh(
            "rank deficient rest",
            mesh,
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                max_particles: 3,
                stiffness: 0.0,
                collision_enabled: false,
                substeps: 1,
                ..settings(0.5)
            },
        )
        .unwrap();
        let before = body.render_positions();
        body.step(1.0 / 60.0, Vec3::ZERO, &[]);
        for (actual, expected) in body.render_positions().iter().zip(&before) {
            assert!(
                (actual - expected).length() < 1.0e-4,
                "rest layout changed: {actual} != {expected}"
            );
        }
        body.reset();
        body.step(1.0 / 60.0, Vec3::ZERO, &[]);
        assert_finite_body(&body);
    }
}

#[test]
fn soft_soft_broad_phase_includes_contact_skin() {
    let mut a = SoftBody::from_mesh(
        "skin a",
        cube_mesh(),
        Vec3::new(-1.01, 0.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let mut b = SoftBody::from_mesh(
        "skin b",
        cube_mesh(),
        Vec3::new(1.01, 0.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    assert!(a.resolve_soft_collision(&mut b) > 0);
}

#[test]
fn soft_soft_cleanup_sweeps_through_rigid_floor() {
    let mut world = World::new(Vec3::ZERO);
    world
        .spawn(
            Body::static_body(
                "floor",
                Shape::Box {
                    half_extents: Vec3::new(10.0, 0.1, 10.0),
                },
                Vec3::new(0.0, -0.1, 0.0),
                Quat::IDENTITY,
            )
            .unwrap(),
        )
        .unwrap();
    let soft_settings = DeformationSettings {
        stiffness: 0.0,
        iterations: 1,
        substeps: 1,
        ..settings(0.5)
    };
    world
        .spawn_soft_body(
            SoftBody::from_mesh(
                "lower",
                cube_mesh(),
                Vec3::new(0.0, 1.0, 0.0),
                Quat::IDENTITY,
                soft_settings,
            )
            .unwrap(),
        )
        .unwrap();
    world
        .spawn_soft_body(
            SoftBody::from_mesh(
                "upper",
                cube_mesh(),
                Vec3::new(0.0, 1.2, 0.0),
                Quat::IDENTITY,
                soft_settings,
            )
            .unwrap(),
        )
        .unwrap();
    world
        .spawn_soft_body(
            SoftBody::from_mesh(
                "third",
                cube_mesh(),
                Vec3::new(0.4, 1.2, 0.0),
                Quat::IDENTITY,
                soft_settings,
            )
            .unwrap(),
        )
        .unwrap();
    world.step(1.0 / 60.0);
    for body in world.soft_bodies() {
        assert!(
            body.particle_positions()
                .iter()
                .all(|point| point.y >= -0.03)
        );
        assert!(
            body.current_collision_mesh()
                .vertices
                .iter()
                .all(|point| point.y >= -0.03)
        );
        assert_finite_body(body);
    }
}

#[test]
fn shape_matching_and_rigid_binding_transforms_are_rest_stable() {
    let shape_source = plane_mesh(2);
    let mut shape_body = SoftBody::from_mesh(
        "shape rest",
        shape_source.clone(),
        Vec3::ZERO,
        Quat::IDENTITY,
        DeformationSettings {
            max_particles: 3,
            stiffness: 1.0,
            collision_enabled: false,
            substeps: 1,
            ..settings(0.5)
        },
    )
    .unwrap()
    .with_variant(DeformationVariant::ShapeMatching);
    let shape_rest = shape_body.render_positions();
    shape_body.step(1.0 / 60.0, Vec3::ZERO, &[]);
    for (actual, expected) in shape_body.render_positions().iter().zip(&shape_rest) {
        assert!((actual - expected).length() < 1.0e-4);
    }
    let rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    for point in shape_body.rest_particle_positions() {
        let target = rotation * point;
        shape_body.apply_radial_displacement(point, 0.001, target - point, 1.0);
    }
    shape_body.step(1.0 / 60.0, Vec3::ZERO, &[]);
    for (actual, source) in shape_body
        .render_positions()
        .iter()
        .zip(shape_source.vertices.iter())
    {
        let expected = rotation * *source;
        assert!(
            (actual - expected).length() < 2.0e-3,
            "shape-matching rotation error: {actual} != {expected}"
        );
    }

    let source_mesh = plane_mesh(2);
    let transforms: [fn(Vec3) -> Vec3; 2] = [
        |point| point + Vec3::new(0.3, -0.2, 0.4),
        |point| Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * point,
    ];
    for transform in transforms {
        let mut body = SoftBody::from_mesh(
            "rigid binding",
            source_mesh.clone(),
            Vec3::ZERO,
            Quat::IDENTITY,
            DeformationSettings {
                max_particles: 3,
                stiffness: 0.0,
                collision_enabled: false,
                substeps: 1,
                ..settings(0.5)
            },
        )
        .unwrap();
        for point in body.rest_particle_positions() {
            let target = transform(point);
            body.apply_radial_displacement(point, 0.001, target - point, 1.0);
        }
        body.step(1.0 / 60.0, Vec3::ZERO, &[]);
        for (actual, source) in body
            .render_positions()
            .iter()
            .zip(source_mesh.vertices.iter())
        {
            let expected = transform(*source);
            assert!(
                (actual - expected).length() < 2.0e-3,
                "rigid binding error: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn cloned_prototype_composes_nonzero_rest_transforms() {
    let old_position = Vec3::new(2.0, 3.0, 4.0);
    let old_rotation = Quat::from_rotation_y(0.3);
    let prototype = SoftBody::from_mesh(
        "positioned prototype",
        cube_mesh(),
        old_position,
        old_rotation,
        settings(0.5),
    )
    .unwrap();
    let new_position = Vec3::new(-4.0, 1.0, 2.0);
    let new_rotation = Quat::from_rotation_z(-0.4);
    let instance = prototype.clone_with_transform("clone", new_position, new_rotation);
    let source_mesh = cube_mesh();
    for (actual, source) in instance
        .render_positions()
        .iter()
        .zip(source_mesh.vertices.iter())
    {
        let expected = new_position + new_rotation * *source;
        assert!(
            (actual - expected).length() < 3.0e-3,
            "incorrect composed transform: {actual} != {expected}"
        );
    }
}

#[test]
fn invalid_huge_rotation_is_rejected() {
    let result = SoftBody::from_mesh(
        "huge rotation",
        cube_mesh(),
        Vec3::ZERO,
        Quat::from_xyzw(3.4e38, 0.0, 0.0, 3.4e38),
        settings(0.5),
    );
    assert!(result.is_err());
}

#[test]
fn degenerate_dense_collision_lod_remains_bounded() {
    let mesh = MeshData {
        vertices: vec![Vec3::ZERO; 100],
        triangles: vec![[0, 1, 2]],
    };
    let body = SoftBody::from_mesh(
        "degenerate LOD",
        mesh,
        Vec3::ZERO,
        Quat::IDENTITY,
        DeformationSettings {
            collision_vertex_limit: 4,
            ..settings(0.5)
        },
    )
    .unwrap();
    let collision = body.current_collision_mesh();
    assert!(collision.vertices.len() <= 4);
    assert!(collision.triangles.is_empty());
    collision.validate().unwrap();
}

#[test]
fn tiny_spacing_is_rejected_without_overflow() {
    let result = SoftBody::from_mesh(
        "tiny spacing",
        cube_mesh(),
        Vec3::ZERO,
        Quat::IDENTITY,
        DeformationSettings {
            target_spacing: 1.0e-40,
            max_particles: 16,
            ..settings(0.5)
        },
    );
    assert!(
        result.is_err(),
        "an impossible lattice should be rejected safely"
    );
}

#[test]
fn static_soft_bodies_are_pinned_but_can_be_authored() {
    let mut pinned = SoftBody::from_mesh(
        "pinned",
        cube_mesh(),
        Vec3::ZERO,
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    pinned.set_static(true);
    let before = pinned.particle_positions();
    pinned.step(1.0 / 60.0, Vec3::Y * -9.81, &[]);
    assert_eq!(pinned.particle_positions(), before);
    pinned.apply_affine_scale(Vec3::ZERO, Vec3::new(1.0, 0.1, 1.0));
    assert!(pinned.max_displacement() > 0.0);
    let pinned_before_contact = pinned.particle_positions();

    let mut dynamic = SoftBody::from_mesh(
        "dynamic",
        cube_mesh(),
        Vec3::new(0.1, 0.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let dynamic_before = dynamic.particle_positions();
    pinned.resolve_soft_collision(&mut dynamic);
    assert_eq!(pinned.particle_positions(), pinned_before_contact);
    assert!(
        dynamic
            .particle_positions()
            .iter()
            .zip(dynamic_before.iter())
            .any(|(after, before)| (after - before).length() > 1.0e-5)
    );
}

#[test]
fn moving_contact_does_not_double_surface_normal_velocity() {
    let mut floor = Body::new(
        "rising floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -0.5, 0.0),
        Quat::IDENTITY,
        1.0,
    )
    .unwrap();
    floor.linear_velocity = Vec3::Y * 2.0;
    let mut sheet = SoftBody::from_mesh(
        "contact sheet",
        plane_mesh(1),
        Vec3::new(0.0, 0.01, 0.0),
        Quat::IDENTITY,
        DeformationSettings {
            stiffness: 0.0,
            iterations: 1,
            substeps: 1,
            ..settings(0.5)
        },
    )
    .unwrap();
    sheet.set_linear_velocity(Vec3::Y * -1.0).unwrap();
    sheet.step(1.0 / 60.0, Vec3::ZERO, &[&floor]);
    let velocities = sheet.particle_velocities();
    assert!(!velocities.is_empty());
    for velocity in velocities {
        assert!(
            (velocity.y - 2.0).abs() < 0.15,
            "surface normal velocity was applied incorrectly: {velocity}"
        );
    }
}

#[test]
fn world_steps_and_removes_soft_bodies_through_public_api() {
    let mut world = World::new(Vec3::ZERO);
    let soft = SoftBody::from_mesh(
        "world soft",
        cube_mesh(),
        Vec3::new(0.0, 2.0, 0.0),
        Quat::IDENTITY,
        settings(0.5),
    )
    .unwrap();
    let id = world.spawn_soft_body(soft).unwrap();
    world.step(1.0 / 60.0);
    assert_eq!(world.soft_len(), 1);
    assert_eq!(world.tick, 1);
    assert!(world.get_soft(id).is_some());
    assert!(world.remove_soft(id).is_some());
    assert!(world.get_soft(id).is_none());
    assert_eq!(world.soft_len(), 0);
}

#[test]
#[ignore = "release-mode synthetic performance benchmark"]
fn synthetic_30k_triangle_benchmark() {
    // Six 51x51 grids give 31,212 triangles and 16,224 source vertices.  A
    // closed mesh exercises both BVH closest-point and interior ray queries.
    let mesh = closed_cube_grid(51);
    assert_eq!(mesh.triangles.len(), 31_212);
    let settings = DeformationSettings {
        target_spacing: 0.25,
        max_particles: 2_048,
        iterations: 2,
        substeps: 1,
        ..DeformationSettings::default()
    };
    let construction_start = Instant::now();
    let mut body = SoftBody::from_mesh(
        "30k triangle benchmark",
        mesh,
        Vec3::ZERO,
        Quat::IDENTITY,
        settings,
    )
    .unwrap();
    let construction = construction_start.elapsed();
    assert!(body.particle_count() <= settings.max_particles);
    for binding in &body.bindings {
        let sum = binding.active().map(|(_, weight)| weight).sum::<f32>();
        assert!((sum - 1.0).abs() < 1.0e-4);
    }
    for (actual, expected) in body
        .render_positions()
        .iter()
        .zip(body.source_mesh().vertices.iter())
    {
        assert!((actual - *expected).length() < 2.0e-3);
    }
    let floor = Body::static_body(
        "benchmark floor",
        Shape::Box {
            half_extents: Vec3::new(10.0, 0.5, 10.0),
        },
        Vec3::new(0.0, -1.5, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    const BENCHMARK_STEPS: u32 = 10;
    let step_start = Instant::now();
    for _ in 0..BENCHMARK_STEPS {
        body.step(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), &[&floor]);
    }
    let steps = step_start.elapsed();
    println!(
        "synthetic 30k triangles: vertices={}, particles={}, construction={construction:?}, steps={steps:?}, average_step={average_step:?}",
        body.source_mesh().vertices.len(),
        body.particle_count(),
        average_step = steps / BENCHMARK_STEPS,
    );
    assert_finite_body(&body);
}
