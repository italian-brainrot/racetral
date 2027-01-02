//! Driven soft-wheel attachment.
//!
//! A wheel carrier is a normal rigid `Body` (and therefore participates in
//! chassis joints and torque), but its ordinary collision shape is disabled.
//! The attached `SoftBody` owns a coarse radial tread layout and supplies the
//! actual ground contact. Particle velocities are *relative to the carrier*;
//! rigid translation/rotation is transported explicitly instead of being
//! integrated a second time.

use super::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct WheelReaction {
    pub body_id: BodyId,
    /// Impulse applied to the wheel carrier. The other body receives its
    /// negative at the same world point.
    pub impulse: Vec3,
    pub point: Vec3,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct WheelStepResult {
    pub stats: SoftBodyStats,
    pub reactions: Vec<WheelReaction>,
}

#[derive(Clone, Debug)]
struct WheelContact {
    particle: usize,
    obstacle: usize,
    normal: Vec3,
    point: Vec3,
    penetration: f32,
    /// Outward deformation of this tread sample from its carrier-local rest
    /// position after contact projection. This is the spring compression.
    compression: f32,
    friction: f32,
}

/// Resultant of several tread samples on the same contact patch. Velocity
/// impulses are solved at this average point, which avoids artificial roll
/// and yaw from processing wide-patch samples sequentially.
#[derive(Clone, Debug)]
struct WheelPatch {
    contacts: Vec<usize>,
    obstacle: usize,
    normal: Vec3,
    point: Vec3,
    particle_velocity: Vec3,
    compression: f32,
    friction: f32,
    normal_impulse: f32,
    tangent_impulse: Vec3,
    impulse: Vec3,
}

impl SoftBody {
    pub fn wheel_attachment(&self) -> Option<&SoftWheelAttachment> {
        self.wheel.as_ref()
    }

    pub fn is_wheel_attached(&self) -> bool {
        self.wheel.is_some()
    }

    /// Attach this mesh to a rigid cylinder carrier and replace the automatic
    /// layout with a coarse radial tread. The source tire mesh is centered and
    /// scaled to the carrier dimensions once; subsequent clones retain the
    /// same local mesh and can be attached to differently sized carriers.
    pub fn attach_wheel(
        &mut self,
        carrier: &Body,
        settings: SoftWheelSettings,
    ) -> Result<(), String> {
        settings.validate()?;
        if carrier.is_static || carrier.mass <= 0.0 {
            return Err("a soft wheel carrier must be dynamic".into());
        }
        let Shape::Cylinder {
            radius,
            half_height,
        } = carrier.shape
        else {
            return Err("a soft wheel carrier must use a cylinder shape".into());
        };
        if !carrier.position.is_finite()
            || !carrier.rotation.is_finite()
            || carrier.rotation.length_squared() <= EPSILON
        {
            return Err("soft wheel carrier transform must be finite".into());
        }
        if self.source_mesh.is_empty() {
            return Err("a soft wheel needs a tire mesh".into());
        }
        let rotation = carrier.rotation.normalize();
        self.center_and_scale_tire_mesh(radius, half_height)?;
        self.rest_position = carrier.position;
        self.rest_rotation = rotation;
        self.binding_gradient = Mat3::IDENTITY;
        self.last_binding_gradient = Mat3::IDENTITY;
        self.deformation_dirty = false;
        self.soft_collision_started = false;
        self.is_static = false;
        self.total_mass = carrier.mass;
        self.gravity_scale = carrier.gravity_scale;

        let segments = settings.radial_segments;
        let rows = settings.width_rows;
        let count = segments
            .checked_mul(rows)
            .ok_or_else(|| "soft wheel particle count overflow".to_string())?;
        if count > self.settings.max_particles {
            return Err(format!(
                "soft wheel radial layout needs {count} particles, exceeding max_particles {}",
                self.settings.max_particles
            ));
        }
        let mut local_positions = Vec::with_capacity(count);
        for row in 0..rows {
            let y = if rows == 1 {
                0.0
            } else {
                -half_height + 2.0 * half_height * row as f32 / (rows - 1) as f32
            };
            for segment in 0..segments {
                let angle = std::f32::consts::TAU * segment as f32 / segments as f32;
                local_positions.push(Vec3::new(angle.cos() * radius, y, angle.sin() * radius));
            }
        }
        let inverse_mass = count as f32 / carrier.mass;
        self.particles = local_positions
            .iter()
            .map(|local| {
                let world = carrier.position + rotation * *local;
                Particle {
                    rest: world,
                    position: world,
                    // Relative deformation velocity, not rigid point velocity.
                    velocity: Vec3::ZERO,
                    inv_mass: inverse_mass,
                    surface: true,
                }
            })
            .collect();
        let circumferential = std::f32::consts::TAU * radius / segments as f32;
        let axial = if rows > 1 {
            2.0 * half_height / (rows - 1) as f32
        } else {
            circumferential
        };
        self.effective_spacing = circumferential.min(axial).max(1.0e-4);
        self.distance_constraints = build_wheel_distances(&self.particles, segments, rows);
        // A radial tread has no useful tetrahedral volume. Local edge blocks
        // and per-row shape clusters are deliberately used instead.
        self.tetrahedra.clear();
        self.clusters = (0..rows)
            .map(|row| {
                let indices = (0..segments)
                    .map(|segment| row * segments + segment)
                    .collect::<Vec<_>>();
                let rest_center = indices
                    .iter()
                    .map(|&index| self.particles[index].rest)
                    .sum::<Vec3>()
                    / indices.len() as f32;
                Cluster {
                    indices,
                    rest_center,
                    rotation: Mat3::IDENTITY,
                    global: false,
                }
            })
            .collect();
        self.collision_mesh =
            decimate_collision_mesh(&self.source_mesh, self.settings.collision_vertex_limit);
        self.collision_vertex_limit = self.settings.collision_vertex_limit;
        self.rebuild_wheel_bindings(&local_positions, carrier.position, rotation)?;
        let particle_count = self.particles.len();
        self.contact_multipliers = vec![0.0; particle_count];
        self.contact_multiplier_normals = vec![Vec3::ZERO; particle_count];
        self.contact_normals = vec![Vec3::ZERO; particle_count];
        self.contact_surface_velocities = vec![Vec3::ZERO; particle_count];
        self.contact_frictions = vec![0.0; particle_count];
        self.contact_active = vec![false; particle_count];
        self.contact_counts = vec![0; particle_count];
        self.last_positions = self.particle_positions();
        self.wheel = Some(SoftWheelAttachment {
            body_id: carrier.id,
            radius,
            half_width: half_height,
            rim_radius: radius * 0.46,
            settings,
            last_position: carrier.position,
            last_rotation: rotation,
        });
        Ok(())
    }

    fn center_and_scale_tire_mesh(&mut self, radius: f32, half_height: f32) -> Result<(), String> {
        let (minimum, maximum) = self
            .source_mesh
            .bounds()
            .ok_or_else(|| "soft wheel mesh bounds are invalid".to_string())?;
        let center = (minimum + maximum) * 0.5;
        let old_radius = ((maximum.x - minimum.x).max(maximum.z - minimum.z) * 0.5).max(EPSILON);
        let old_half_height = ((maximum.y - minimum.y) * 0.5).max(EPSILON);
        let radial_scale = radius / old_radius;
        let axial_scale = half_height / old_half_height;
        if !radial_scale.is_finite()
            || !axial_scale.is_finite()
            || radial_scale <= 0.0
            || axial_scale <= 0.0
        {
            return Err("soft wheel mesh cannot be scaled to its carrier".into());
        }
        for vertex in &mut self.source_mesh.vertices {
            *vertex = Vec3::new(
                (vertex.x - center.x) * radial_scale,
                (vertex.y - center.y) * axial_scale,
                (vertex.z - center.z) * radial_scale,
            );
        }
        self.source_mesh.validate()?;
        Ok(())
    }

    fn rebuild_wheel_bindings(
        &mut self,
        local_positions: &[Vec3],
        position: Vec3,
        rotation: Quat,
    ) -> Result<(), String> {
        let grid = ParticleGrid::new(local_positions, self.effective_spacing);
        let rest_positions = self
            .particles
            .iter()
            .map(|particle| particle.rest)
            .collect::<Vec<_>>();
        let mut nearest = Vec::with_capacity(8);
        let (bindings, offsets) = build_vertex_bindings(
            &self.source_mesh,
            local_positions,
            self.effective_spacing,
            &grid,
            &rest_positions,
            position,
            rotation,
            &mut nearest,
        );
        let (collision_bindings, collision_offsets) = if self.collision_mesh == self.source_mesh {
            (bindings.clone(), offsets.clone())
        } else {
            build_vertex_bindings(
                &self.collision_mesh,
                local_positions,
                self.effective_spacing,
                &grid,
                &rest_positions,
                position,
                rotation,
                &mut nearest,
            )
        };
        self.bindings = bindings;
        self.binding_offsets = offsets;
        self.collision_bindings = collision_bindings;
        self.collision_binding_offsets = collision_offsets;
        self.binding_gradient = Mat3::IDENTITY;
        self.last_binding_gradient = Mat3::IDENTITY;
        Ok(())
    }

    /// Transport rest geometry, current geometry, bindings, and sweep history
    /// by the carrier's incremental rigid transform. In particular, rest
    /// positions must rotate too, or shape matching would interpret wheel spin
    /// as elastic deformation.
    fn transport_attached_wheel(&mut self, position: Vec3, rotation: Quat) {
        let Some((old_position, old_rotation)) = self
            .wheel
            .as_ref()
            .map(|wheel| (wheel.last_position, wheel.last_rotation))
        else {
            return;
        };
        let relative_rotation = rotation * old_rotation.conjugate();
        let matrix = Mat3::from_quat(relative_rotation);
        let translation = position - matrix * old_position;
        let transform = |point: Vec3| translation + matrix * point;
        for particle in &mut self.particles {
            particle.rest = transform(particle.rest);
            particle.position = transform(particle.position);
            particle.velocity = matrix * particle.velocity;
        }
        for offset in &mut self.binding_offsets {
            *offset = matrix * *offset;
        }
        for offset in &mut self.collision_binding_offsets {
            *offset = matrix * *offset;
        }
        for tetrahedron in &mut self.tetrahedra {
            for edge in &mut tetrahedron.rest_edges {
                *edge = matrix * *edge;
            }
        }
        for cluster in &mut self.clusters {
            cluster.rest_center = transform(cluster.rest_center);
            cluster.rotation = matrix * cluster.rotation * matrix.transpose();
        }
        for point in &mut self.last_positions {
            *point = transform(*point);
        }
        self.binding_gradient = matrix * self.binding_gradient * matrix.transpose();
        self.last_binding_gradient = matrix * self.last_binding_gradient * matrix.transpose();
        self.rest_position = position;
        self.rest_rotation = rotation;
        if let Some(wheel) = &mut self.wheel {
            wheel.last_position = position;
            wheel.last_rotation = rotation;
        }
    }

    /// Translate the rest frame with a positional carrier correction without
    /// rotating the deformation a second time.
    fn translate_attached_wheel(&mut self, delta: Vec3) {
        for particle in &mut self.particles {
            particle.rest += delta;
            particle.position += delta;
        }
        for point in &mut self.last_positions {
            *point += delta;
        }
        self.rest_position += delta;
        if let Some(wheel) = &mut self.wheel {
            wheel.last_position += delta;
        }
    }

    pub(crate) fn step_attached_wheel(
        &mut self,
        dt: f32,
        carrier: &mut Body,
        obstacles: &[&Body],
    ) -> WheelStepResult {
        let mut result = WheelStepResult::default();
        if self.is_static
            || self.wheel.is_none()
            || !dt.is_finite()
            || dt <= 0.0
            || carrier.is_static
            || !self.settings.collision_enabled
        {
            return result;
        }
        let settings = self
            .wheel
            .as_ref()
            .expect("wheel attachment checked above")
            .settings;
        self.transport_attached_wheel(carrier.position, carrier.rotation);

        // Recovery and integration affect only relative deformation. The
        // carrier's gravity and rotation have already been integrated by World.
        let recovery = (-settings.recovery_rate * dt).exp().clamp(0.0, 1.0);
        let damping = (-self.settings.damping * dt).exp().clamp(0.0, 1.0);
        for particle in &mut self.particles {
            particle.position = particle.rest + (particle.position - particle.rest) * recovery;
            particle.velocity *= damping;
        }
        for particle in &mut self.particles {
            particle.position += particle.velocity * dt;
            if !particle.position.is_finite() {
                particle.position = particle.rest;
                particle.velocity = Vec3::ZERO;
            }
        }

        if self.settings.stiffness > 0.0 {
            for constraint in &mut self.distance_constraints {
                constraint.lambda = 0.0;
            }
            let iterations = self.settings.iterations.clamp(1, MAX_ITERATIONS);
            for _ in 0..iterations {
                match self.variant {
                    DeformationVariant::VbdMesh => {
                        let stiffness = self.normalized_stiffness() * 0.8;
                        let particles = &mut self.particles;
                        for constraint in &mut self.distance_constraints {
                            solve_distance_constraint(particles, constraint, stiffness, false);
                        }
                    }
                    DeformationVariant::ParticleXpbd => self.solve_particle_xpbd(),
                    DeformationVariant::ShapeMatching => {
                        self.solve_wheel_shape_matching(carrier);
                        let stiffness = self.normalized_stiffness() * 0.15;
                        let particles = &mut self.particles;
                        for constraint in &mut self.distance_constraints {
                            solve_distance_constraint(particles, constraint, stiffness, false);
                        }
                    }
                }
                self.solve_wheel_radial_springs(carrier, settings);
            }
        }

        // Positional elastic/contact projections intentionally do not feed
        // artificial recoil velocity back into the simulation. The carrier
        // supplies physical contact velocity; particle velocities remain a
        // damped relative-deformation state.
        let mut contacts = self.detect_wheel_contacts(carrier, obstacles, dt);
        self.correct_wheel_contacts(carrier, obstacles, &mut contacts, settings);
        let mut patches = self.build_wheel_patches(carrier, obstacles, &contacts);
        let contact_iterations = self.settings.iterations.clamp(1, 4);
        for iteration in 0..contact_iterations {
            self.solve_wheel_contact_velocities(
                carrier,
                obstacles,
                &mut patches,
                settings,
                iteration == 0,
                dt,
            );
        }

        for patch in &patches {
            let obstacle = obstacles[patch.obstacle];
            if !obstacle.is_static && patch.impulse.length_squared() > 1.0e-12 {
                result.reactions.push(WheelReaction {
                    body_id: obstacle.id,
                    impulse: patch.impulse,
                    point: patch.point,
                });
            }
        }
        result.stats.contacts = contacts.len();
        result.stats.max_penetration = contacts
            .iter()
            .map(|contact| contact.penetration)
            .fold(0.0_f32, f32::max);
        result.stats.iterations = self.settings.iterations;
        result.stats.substeps = 1;
        result.stats.max_constraint_error = self.constraint_error();
        self.last_positions = self.particle_positions();
        self.deformation_dirty = false;
        self.update_binding_gradient();
        self.last_binding_gradient = self.binding_gradient;
        result
    }

    /// Fit each axial tread row with a cheap rigid rotation in the wheel's
    /// radial plane. This is the wheel-specific shape-matching path: it avoids
    /// a general 3D polar decomposition for every row and every iteration.
    fn solve_wheel_shape_matching(&mut self, carrier: &Body) {
        let stiffness = self.normalized_stiffness();
        if stiffness <= 0.0 {
            return;
        }
        let inverse_rotation = carrier.rotation.conjugate();
        let relaxation = stiffness * 0.08;
        let maximum = self.effective_spacing * 2.0;
        for cluster_index in 0..self.clusters.len() {
            let indices = self.clusters[cluster_index].indices.clone();
            if indices.len() < 2 {
                continue;
            }
            let count = indices.len() as f32;
            let mut rest_center = Vec3::ZERO;
            let mut current_center = Vec3::ZERO;
            for &index in &indices {
                rest_center += inverse_rotation * (self.particles[index].rest - carrier.position);
                current_center +=
                    inverse_rotation * (self.particles[index].position - carrier.position);
            }
            rest_center /= count;
            current_center /= count;
            let mut real = 0.0;
            let mut imaginary = 0.0;
            let mut rest_norm = 0.0;
            for &index in &indices {
                let rest = inverse_rotation * (self.particles[index].rest - carrier.position)
                    - rest_center;
                let current = inverse_rotation
                    * (self.particles[index].position - carrier.position)
                    - current_center;
                // Complex least squares for current = q * rest in X/Z.
                real += current.x * rest.x + current.z * rest.z;
                imaginary += current.z * rest.x - current.x * rest.z;
                rest_norm += rest.x * rest.x + rest.z * rest.z;
            }
            if rest_norm <= EPSILON || !real.is_finite() || !imaginary.is_finite() {
                continue;
            }
            let length = (real * real + imaginary * imaginary).sqrt();
            if length <= EPSILON {
                continue;
            }
            let qx = real / length;
            let qz = imaginary / length;
            for &index in &indices {
                let rest = inverse_rotation * (self.particles[index].rest - carrier.position)
                    - rest_center;
                let target = Vec3::new(
                    current_center.x + qx * rest.x - qz * rest.z,
                    current_center.y + rest.y,
                    current_center.z + qx * rest.z + qz * rest.x,
                );
                let current_position =
                    inverse_rotation * (self.particles[index].position - carrier.position);
                let mut correction = carrier.rotation * (target - current_position) * relaxation;
                if correction.length_squared() > maximum * maximum {
                    correction = correction.normalize() * maximum;
                }
                self.particles[index].position += correction;
            }
        }
    }

    fn solve_wheel_radial_springs(&mut self, carrier: &Body, settings: SoftWheelSettings) {
        let stiffness = self.normalized_stiffness();
        if stiffness <= 0.0 {
            return;
        }
        let inverse_rotation = carrier.rotation.conjugate();
        let Some(maximum) = self
            .wheel
            .as_ref()
            .map(|wheel| wheel.radius * settings.max_deflection_ratio)
        else {
            return;
        };
        for particle in &mut self.particles {
            let rest_local = inverse_rotation * (particle.rest - carrier.position);
            let current_local = inverse_rotation * (particle.position - carrier.position);
            let rest_radial = Vec3::new(rest_local.x, 0.0, rest_local.z);
            let current_radial = Vec3::new(current_local.x, 0.0, current_local.z);
            let rest_length = rest_radial.length();
            let current_length = current_radial.length();
            let direction = if current_length > EPSILON {
                current_radial / current_length
            } else if rest_length > EPSILON {
                rest_radial / rest_length
            } else {
                Vec3::X
            };
            let radial_error = current_length - rest_length;
            let mut correction = direction * (-radial_error * stiffness * 0.12);
            correction.y = (rest_local.y - current_local.y) * stiffness * 0.025;
            particle.position += carrier.rotation * correction;
            let displacement = particle.position - particle.rest;
            if displacement.length_squared() > maximum * maximum {
                particle.position = particle.rest + displacement.normalize() * maximum;
            }
        }
    }

    fn detect_wheel_contacts(
        &self,
        carrier: &Body,
        obstacles: &[&Body],
        dt: f32,
    ) -> Vec<WheelContact> {
        let Some(wheel) = &self.wheel else {
            return Vec::new();
        };
        let settings = wheel.settings;
        let (mut minimum, mut maximum) =
            carrier.shape.world_aabb(carrier.position, carrier.rotation);
        let motion = (carrier.linear_velocity.length()
            + carrier.angular_velocity.length() * wheel.radius)
            * dt;
        let expansion = Vec3::splat(
            wheel.radius * settings.max_deflection_ratio + settings.contact_skin + motion + 0.02,
        );
        minimum -= expansion;
        maximum += expansion;
        let candidates = obstacles
            .iter()
            .enumerate()
            .filter(|(_, body)| {
                body.collision_enabled
                    && body.id != carrier.id
                    && overlaps_aabb(
                        minimum,
                        maximum,
                        body.shape.world_aabb(body.position, body.rotation).0,
                        body.shape.world_aabb(body.position, body.rotation).1,
                    )
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            return Vec::new();
        }
        let start_positions = self.last_positions.clone();
        let mut contacts = Vec::new();
        for (index, particle) in self.particles.iter().enumerate() {
            let start = start_positions.get(index).copied().unwrap_or(particle.rest);
            for &obstacle_index in &candidates {
                let obstacle = obstacles[obstacle_index];
                let Some(projection) = projection_for_motion(
                    start,
                    particle.position,
                    obstacle,
                    settings.contact_skin,
                ) else {
                    continue;
                };
                let point = (particle.position + projection.point) * 0.5;
                let friction = (carrier.friction * obstacle.friction).sqrt().max(0.0);
                contacts.push(WheelContact {
                    particle: index,
                    obstacle: obstacle_index,
                    normal: projection.normal.normalize(),
                    point,
                    penetration: projection.penetration.max(0.0),
                    compression: 0.0,
                    friction,
                });
            }
        }
        contacts
    }

    fn build_wheel_patches(
        &self,
        carrier: &Body,
        _obstacles: &[&Body],
        contacts: &[WheelContact],
    ) -> Vec<WheelPatch> {
        let mut patches: Vec<WheelPatch> = Vec::new();
        for (index, contact) in contacts.iter().enumerate() {
            let existing = patches.iter_mut().find(|patch| {
                let patch_normal = if patch.normal.length_squared() > EPSILON {
                    patch.normal.normalize()
                } else {
                    contact.normal
                };
                patch.obstacle == contact.obstacle && patch_normal.dot(contact.normal) > 0.995
            });
            if let Some(patch) = existing {
                patch.contacts.push(index);
                patch.normal += contact.normal;
                patch.point += contact.point;
                patch.particle_velocity += self.particles[contact.particle].velocity;
                patch.compression += contact.compression;
            } else {
                patches.push(WheelPatch {
                    contacts: vec![index],
                    obstacle: contact.obstacle,
                    normal: contact.normal,
                    point: contact.point,
                    particle_velocity: self.particles[contact.particle].velocity,
                    compression: contact.compression,
                    friction: contact.friction,
                    normal_impulse: 0.0,
                    tangent_impulse: Vec3::ZERO,
                    impulse: Vec3::ZERO,
                });
            }
        }
        for patch in &mut patches {
            let count = patch.contacts.len() as f32;
            patch.point /= count;
            patch.particle_velocity /= count;
            patch.compression /= count;
            patch.normal = if patch.normal.length_squared() > EPSILON {
                patch.normal.normalize()
            } else {
                Vec3::Y
            };
            // Coarse axial rows can produce slightly different contact
            // counts during a turn. Evaluate the resultant at the tire
            // midplane so those rows cannot invent roll/yaw torque. The
            // per-particle positional pass still preserves axial deformation.
            let axle = carrier.rotation * Vec3::Y;
            let axial_offset = (patch.point - carrier.position).dot(axle);
            patch.point -= axle * axial_offset;
        }
        patches
    }

    fn solve_wheel_contact_velocities(
        &mut self,
        carrier: &mut Body,
        obstacles: &[&Body],
        patches: &mut [WheelPatch],
        settings: SoftWheelSettings,
        apply_normal: bool,
        dt: f32,
    ) {
        for patch in patches {
            let obstacle = obstacles[patch.obstacle];
            // Normal impact/support is driven by carrier translation, not by
            // the high tangential speed of material samples rotating through
            // a contact patch. Friction below still uses full surface speed.
            let center_relative =
                carrier.linear_velocity - body_point_velocity(obstacle, patch.point);
            let normal_velocity =
                center_relative.dot(patch.normal) + patch.particle_velocity.dot(patch.normal);
            let effective_mass = carrier.effective_inverse_mass_at(patch.point, patch.normal)
                + carrier.inv_mass() * settings.contact_compliance;
            if apply_normal && effective_mass > EPSILON {
                // A compliant contact supports the carrier through tread
                // compression instead of imposing a rigid zero-penetration
                // constraint. The damper is critical-ish for the patch's
                // effective mass and only acts while approaching.
                let spring_per_metre = settings.contact_stiffness * patch.contacts.len() as f32;
                let spring_force = spring_per_metre * patch.compression;
                let mass = effective_mass.recip();
                let damping =
                    2.0 * settings.contact_damping_ratio * (spring_per_metre * mass).sqrt();
                let approach_speed = (-normal_velocity).max(0.0);
                let compliant_impulse = ((spring_force + damping * approach_speed) * dt).max(0.0);
                // Fast impacts need a non-penetration impulse to avoid
                // tunnelling and a spring-only launch. Once the impact speed
                // is low, the compliant term takes over and permits loaded
                // tread compression under gravity.
                let impact_impulse = if normal_velocity < -0.5 {
                    -normal_velocity / effective_mass
                } else {
                    0.0
                };
                patch.normal_impulse = compliant_impulse.max(impact_impulse);
                let impulse = patch.normal * patch.normal_impulse;
                carrier.apply_impulse_at(impulse, patch.point);
                patch.impulse += impulse;
            }

            let relative = wheel_point_velocity(carrier, patch.point) + patch.particle_velocity
                - body_point_velocity(obstacle, patch.point);
            let normal_component = relative.dot(patch.normal);
            let tangent = relative - patch.normal * normal_component;
            let tangent_speed = tangent.length();
            if tangent_speed <= 1.0e-5 {
                continue;
            }
            let tangent_direction = tangent / tangent_speed;
            let effective_mass = carrier.effective_inverse_mass_at(patch.point, tangent_direction)
                + carrier.inv_mass() * settings.contact_compliance;
            if effective_mass <= EPSILON {
                continue;
            }
            let old_tangent = patch.tangent_impulse;
            let mut new_tangent =
                old_tangent - tangent_direction * (tangent_speed / effective_mass);
            let maximum = patch.friction * patch.normal_impulse;
            if new_tangent.length_squared() > maximum * maximum {
                new_tangent = if maximum > 0.0 {
                    new_tangent.normalize() * maximum
                } else {
                    Vec3::ZERO
                };
            }
            let delta = new_tangent - old_tangent;
            carrier.apply_impulse_at(delta, patch.point);
            patch.tangent_impulse = new_tangent;
            patch.impulse += delta;
        }
    }

    fn correct_wheel_contacts(
        &mut self,
        carrier: &mut Body,
        obstacles: &[&Body],
        contacts: &mut [WheelContact],
        settings: SoftWheelSettings,
    ) {
        // Most positional correction belongs to the tread, not the carrier.
        // The compliant normal force below supports the carrier; moving the
        // carrier by the whole penetration would make the tire rigid again.
        let core_fraction = 0.0;
        for _pass in 0..2 {
            for contact in contacts.iter_mut() {
                let obstacle = obstacles[contact.obstacle];
                let current = self.particles[contact.particle].position;
                let Some(projection) = project_point(current, obstacle, settings.contact_skin)
                else {
                    continue;
                };
                let delta = projection.point - current;
                if !delta.is_finite() || delta.length_squared() <= 1.0e-12 {
                    continue;
                }
                let correction = delta * settings.positional_correction;
                let carrier_correction = correction * core_fraction;
                carrier.position += carrier_correction;
                self.translate_attached_wheel(carrier_correction);
                self.particles[contact.particle].position += correction * (1.0 - core_fraction);
                contact.point += correction;
                contact.penetration = (projection.point - current).length();
                let updated = self.particles[contact.particle].position;
                contact.compression = (updated - self.particles[contact.particle].rest)
                    .dot(contact.normal)
                    .max(0.0);
            }
        }
        let Some(maximum) = self
            .wheel
            .as_ref()
            .map(|wheel| wheel.radius * settings.max_deflection_ratio)
        else {
            return;
        };
        for contact in contacts.iter_mut() {
            let excess = contact.compression - maximum;
            if excess <= 1.0e-5 {
                continue;
            }
            // Move the rest frame/carrier out by the excess while keeping
            // this contacted sample at its projected terrain position.
            // This is a positional safety limit, not an added impulse.
            let correction = contact.normal * excess;
            carrier.position += correction;
            self.translate_attached_wheel(correction);
            self.particles[contact.particle].position -= correction;
            contact.compression -= excess;
        }
    }
}

fn build_wheel_distances(
    particles: &[Particle],
    segments: usize,
    rows: usize,
) -> Vec<DistanceConstraint> {
    let mut result = Vec::with_capacity(segments * rows * 3);
    let mut add = |a: usize, b: usize| {
        let rest_length = (particles[a].rest - particles[b].rest).length();
        if rest_length > EPSILON {
            result.push(DistanceConstraint {
                a,
                b,
                rest_length,
                surface: true,
                lambda: 0.0,
            });
        }
    };
    for row in 0..rows {
        for segment in 0..segments {
            add(
                row * segments + segment,
                row * segments + (segment + 1) % segments,
            );
        }
    }
    for row in 0..rows.saturating_sub(1) {
        for segment in 0..segments {
            let next = (segment + 1) % segments;
            add(row * segments + segment, (row + 1) * segments + segment);
            // One diagonal per cell resists shear without turning the tread
            // into a dense tetrahedral mesh.
            add(row * segments + segment, (row + 1) * segments + next);
        }
    }
    result
}

fn wheel_point_velocity(carrier: &Body, point: Vec3) -> Vec3 {
    carrier.linear_velocity + carrier.angular_velocity.cross(point - carrier.position)
}

fn overlaps_aabb(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool {
    a_max.x >= b_min.x
        && b_max.x >= a_min.x
        && a_max.y >= b_min.y
        && b_max.y >= a_min.y
        && a_max.z >= b_min.z
        && b_max.z >= a_min.z
}
