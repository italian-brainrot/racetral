use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat3, Quat, Vec3};

use crate::{
    Body, BodyId,
    body::apply_impulse,
    collision::{self, Contact},
    deformation::{SoftBody, SoftBodyId},
    joint::{RevoluteJoint, RevoluteJointId},
};

/// Renderer-independent rigid-body world.
///
/// The world deliberately has no ECS, window, asset, or rendering types. A
/// caller owns a fixed timestep and calls [`World::step`] when it is ready to
/// advance the simulation.
pub struct World {
    bodies: Vec<Option<Body>>,
    next_id: u64,
    soft_bodies: Vec<Option<SoftBody>>,
    next_soft_id: u64,
    joints: Vec<Option<RevoluteJoint>>,
    next_joint_id: u64,
    pub gravity: Vec3,
    /// Minimum number of solver substeps per call to [`World::step`].
    pub base_substeps: u32,
    /// Upper bound for motion-adaptive substeps.
    pub max_substeps: u32,
    pub solver_iterations: usize,
    pub position_iterations: usize,
    pub contact_slop: f32,
    pub correction_percent: f32,
    /// Spatial-hash cell size used by the broad phase. Large AABBs are kept
    /// in a separate list when they would occupy too many cells.
    pub broad_phase_cell_size: f32,
    /// Candidate pairs from the most recent broad-phase pass, for diagnostics.
    pub broad_phase_candidate_pairs: usize,
    /// Contact projections from the most recent soft-body step.
    pub soft_body_contacts: usize,
    /// Number of fixed calls to [`World::step`], not renderer frames.
    pub tick: u64,
}

impl Default for World {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, -9.81, 0.0))
    }
}

impl World {
    pub fn new(gravity: Vec3) -> Self {
        Self {
            bodies: Vec::new(),
            next_id: 0,
            soft_bodies: Vec::new(),
            next_soft_id: 0,
            joints: Vec::new(),
            next_joint_id: 0,
            gravity,
            base_substeps: 4,
            max_substeps: 64,
            solver_iterations: 10,
            position_iterations: 4,
            contact_slop: 0.001,
            correction_percent: 0.2,
            broad_phase_cell_size: 2.0,
            broad_phase_candidate_pairs: 0,
            soft_body_contacts: 0,
            tick: 0,
        }
    }

    pub fn spawn(&mut self, mut body: Body) -> Result<BodyId, String> {
        body.validate_properties()?;
        let id = BodyId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| "body ID space exhausted".to_string())?;
        body.id = id;
        self.bodies.push(Some(body));
        Ok(id)
    }

    /// Spawn a renderer-independent deformable body. Soft-body IDs are stable
    /// for the lifetime of this world and are independent of rigid Body IDs.
    pub fn spawn_soft_body(&mut self, mut body: SoftBody) -> Result<SoftBodyId, String> {
        let id = SoftBodyId(self.next_soft_id);
        self.next_soft_id = self
            .next_soft_id
            .checked_add(1)
            .ok_or_else(|| "soft-body ID space exhausted".to_string())?;
        body.id = id;
        self.soft_bodies.push(Some(body));
        Ok(id)
    }

    pub fn remove_soft(&mut self, id: SoftBodyId) -> Option<SoftBody> {
        let index = self.soft_index(id)?;
        self.soft_bodies[index].take()
    }

    pub fn remove(&mut self, id: BodyId) -> Option<Body> {
        let index = self.index(id)?;
        let body = self.bodies[index].take();
        for slot in &mut self.joints {
            if slot
                .as_ref()
                .is_some_and(|joint| joint.body_a == id || joint.body_b == id)
            {
                *slot = None;
            }
        }
        body
    }

    pub fn clear(&mut self) {
        self.bodies.clear();
        self.next_id = 0;
        self.soft_bodies.clear();
        self.next_soft_id = 0;
        self.joints.clear();
        self.next_joint_id = 0;
        self.broad_phase_candidate_pairs = 0;
        self.soft_body_contacts = 0;
        self.tick = 0;
    }

    pub fn get_soft(&self, id: SoftBodyId) -> Option<&SoftBody> {
        self.soft_bodies.get(self.soft_index(id)?)?.as_ref()
    }

    pub fn get_soft_mut(&mut self, id: SoftBodyId) -> Option<&mut SoftBody> {
        let index = self.soft_index(id)?;
        self.soft_bodies.get_mut(index)?.as_mut()
    }

    pub fn get(&self, id: BodyId) -> Option<&Body> {
        self.bodies.get(self.index(id)?)?.as_ref()
    }

    pub fn get_mut(&mut self, id: BodyId) -> Option<&mut Body> {
        let index = self.index(id)?;
        self.bodies.get_mut(index)?.as_mut()
    }

    pub fn body_named(&self, name: &str) -> Option<&Body> {
        self.bodies.iter().flatten().find(|body| body.name == name)
    }

    pub fn bodies(&self) -> impl Iterator<Item = &Body> {
        self.bodies.iter().flatten()
    }

    pub fn bodies_mut(&mut self) -> impl Iterator<Item = &mut Body> {
        self.bodies.iter_mut().flatten()
    }

    pub fn soft_bodies(&self) -> impl Iterator<Item = &SoftBody> {
        self.soft_bodies.iter().flatten()
    }

    pub fn soft_bodies_mut(&mut self) -> impl Iterator<Item = &mut SoftBody> {
        self.soft_bodies.iter_mut().flatten()
    }

    pub fn soft_body_named(&self, name: &str) -> Option<&SoftBody> {
        self.soft_bodies
            .iter()
            .flatten()
            .find(|body| body.name == name)
    }

    pub fn soft_body_named_mut(&mut self, name: &str) -> Option<&mut SoftBody> {
        self.soft_bodies
            .iter_mut()
            .flatten()
            .find(|body| body.name == name)
    }

    /// Queue a world-space torque for the next call to [`World::step`].
    ///
    /// The torque is integrated over every substep of that fixed step. For a
    /// motor between two bodies, queue the torque on one body and its negative
    /// on the other so angular momentum is conserved.
    pub fn apply_torque(&mut self, id: BodyId, torque: Vec3) -> Result<(), String> {
        if !torque.is_finite() {
            return Err("torque must be finite".into());
        }
        let body = self
            .get_mut(id)
            .ok_or_else(|| "cannot apply torque to a missing body".to_string())?;
        if body.is_static {
            return Err("cannot apply torque to a static body".into());
        }
        let accumulated = body.torque_accumulator + torque;
        if !accumulated.is_finite() {
            return Err("torque accumulator must remain finite".into());
        }
        body.torque_accumulator = accumulated;
        Ok(())
    }

    /// Add a rigid revolute joint. The axle axes must already be aligned and
    /// the anchors may be offset; positional correction will bring them
    /// together without adding suspension travel.
    pub fn add_revolute_joint(
        &mut self,
        body_a: BodyId,
        body_b: BodyId,
        anchor_a_local: Vec3,
        anchor_b_local: Vec3,
        axis_a_local: Vec3,
        axis_b_local: Vec3,
    ) -> Result<RevoluteJointId, String> {
        if body_a == body_b {
            return Err("a revolute joint needs two distinct bodies".into());
        }
        self.index(body_a)
            .ok_or_else(|| "revolute joint body A is missing".to_string())?;
        self.index(body_b)
            .ok_or_else(|| "revolute joint body B is missing".to_string())?;
        let (a, b) = self.pair(body_a, body_b);
        let joint = RevoluteJoint::new(
            a,
            b,
            anchor_a_local,
            anchor_b_local,
            axis_a_local,
            axis_b_local,
        )?;
        let id = RevoluteJointId(self.next_joint_id);
        self.next_joint_id = self
            .next_joint_id
            .checked_add(1)
            .ok_or_else(|| "revolute joint ID space exhausted".to_string())?;
        self.joints.push(Some(joint));
        Ok(id)
    }

    /// Number of rigid bodies. Use [`World::physical_len`] for rigid plus
    /// deformable bodies.
    pub fn len(&self) -> usize {
        self.bodies.iter().flatten().count()
    }

    pub fn rigid_len(&self) -> usize {
        self.len()
    }

    pub fn soft_len(&self) -> usize {
        self.soft_bodies.iter().flatten().count()
    }

    pub fn physical_len(&self) -> usize {
        self.len() + self.soft_len()
    }

    pub fn is_empty(&self) -> bool {
        self.physical_len() == 0
    }

    fn index(&self, id: BodyId) -> Option<usize> {
        let index = usize::try_from(id.0).ok()?;
        (index < self.bodies.len() && self.bodies[index].is_some()).then_some(index)
    }

    fn soft_index(&self, id: SoftBodyId) -> Option<usize> {
        let index = usize::try_from(id.0).ok()?;
        (index < self.soft_bodies.len() && self.soft_bodies[index].is_some()).then_some(index)
    }

    /// Advance by a caller-provided fixed timestep.
    ///
    /// The number of substeps is increased for fast-moving small shapes. This
    /// is not a replacement for a full swept CCD system, but it substantially
    /// reduces tunneling while the engine is being developed.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let substeps = self.choose_substeps(dt);
        let substep_dt = dt / substeps as f32;
        self.soft_body_contacts = 0;
        for _ in 0..substeps {
            self.substep(substep_dt);
        }
        self.step_soft_bodies(dt);
        for body in self.bodies_mut() {
            body.torque_accumulator = Vec3::ZERO;
        }
        self.tick = self.tick.saturating_add(1);
    }

    /// Advance attached tires inside the rigid substep loop. The carrier is
    /// temporarily removed from the rigid array so the wheel solver can mutate
    /// it while reading the other bodies as contact obstacles. Reactions are
    /// applied after the carrier is restored.
    fn step_attached_wheels(&mut self, dt: f32) {
        let bodies = &mut self.bodies;
        let soft_bodies = &mut self.soft_bodies;
        let joints = &self.joints;
        let mut contacts = 0_usize;
        for soft in soft_bodies.iter_mut().flatten() {
            let Some(body_id) = soft.wheel_attachment().map(|wheel| wheel.body_id) else {
                continue;
            };
            let core_index = body_id.0 as usize;
            let Some(Some(mut carrier)) = bodies.get_mut(core_index).map(Option::take) else {
                continue;
            };
            // The tire owns contact for an attached carrier. Enforce this here
            // as well as in the harness so direct Rust callers cannot get a
            // second rigid proxy contact by forgetting the flag.
            carrier.collision_enabled = false;
            let excluded = joints
                .iter()
                .flatten()
                .filter(|joint| joint.body_a == body_id || joint.body_b == body_id)
                .map(|joint| {
                    if joint.body_a == body_id {
                        joint.body_b
                    } else {
                        joint.body_a
                    }
                })
                .collect::<BTreeSet<_>>();
            let result = {
                let obstacles = bodies
                    .iter()
                    .flatten()
                    .filter(|body| {
                        body.id != body_id && body.collision_enabled && !excluded.contains(&body.id)
                    })
                    .collect::<Vec<_>>();
                soft.step_attached_wheel(dt, &mut carrier, &obstacles)
            };
            bodies[core_index] = Some(carrier);
            contacts = contacts.saturating_add(result.stats.contacts);
            for reaction in result.reactions {
                if let Some(body) = bodies
                    .get_mut(reaction.body_id.0 as usize)
                    .and_then(Option::as_mut)
                {
                    body.apply_impulse_at(-reaction.impulse, reaction.point);
                }
            }
        }
        self.soft_body_contacts = self.soft_body_contacts.saturating_add(contacts);
    }

    fn step_soft_bodies(&mut self, dt: f32) {
        let gravity = self.gravity;
        let rigid: Vec<&Body> = self
            .bodies
            .iter()
            .flatten()
            .filter(|body| body.collision_enabled)
            .collect();
        let mut contacts = 0_usize;
        for body in self.soft_bodies.iter_mut().flatten() {
            if body.is_wheel_attached() {
                continue;
            }
            let stats = body.step(dt, gravity, &rigid);
            contacts = contacts.saturating_add(stats.contacts);
        }
        for body in self.soft_bodies.iter_mut().flatten() {
            if !body.is_wheel_attached() {
                body.begin_soft_collision();
            }
        }

        // Soft/soft contacts are resolved after the independent solver passes
        // and followed by a rigid-contact cleanup so they cannot push a body
        // through the floor. Split borrowing keeps both bodies mutable without
        // unsafe code or a central particle arena.
        for i in 0..self.soft_bodies.len() {
            for j in i + 1..self.soft_bodies.len() {
                if self.soft_bodies[i].is_none()
                    || self.soft_bodies[j].is_none()
                    || self.soft_bodies[i]
                        .as_ref()
                        .is_some_and(SoftBody::is_wheel_attached)
                    || self.soft_bodies[j]
                        .as_ref()
                        .is_some_and(SoftBody::is_wheel_attached)
                {
                    continue;
                }
                let (left, right) = self.soft_bodies.split_at_mut(j);
                let (Some(a), Some(b)) = (left[i].as_mut(), right[0].as_mut()) else {
                    continue;
                };
                contacts = contacts.saturating_add(a.resolve_soft_collision(b));
            }
        }
        for body in self.soft_bodies.iter_mut().flatten() {
            if body.is_wheel_attached() {
                continue;
            }
            body.end_soft_collision();
            let stats = body.resolve_rigid_contacts(&rigid);
            contacts = contacts.saturating_add(stats.contacts);
        }
        self.soft_body_contacts = self.soft_body_contacts.saturating_add(contacts);
    }

    fn choose_substeps(&self, dt: f32) -> u32 {
        let mut result = self.base_substeps.max(1);
        for body in self.bodies() {
            if body.is_static {
                continue;
            }
            let feature_size = match body.shape {
                crate::Shape::Box { half_extents } => half_extents.min_element(),
                crate::Shape::Sphere { radius } => radius,
                crate::Shape::Capsule { radius, .. } | crate::Shape::Cylinder { radius, .. } => {
                    radius
                }
            };
            let angular_motion = body.angular_velocity.length() * body.shape.bounding_radius();
            let motion = (body.linear_velocity.length() + angular_motion) * dt;
            let needed = (motion / (feature_size.max(0.01) * 0.25)).ceil() as u32;
            result = result.max(needed.max(1));
        }
        result.clamp(1, self.max_substeps.max(1))
    }

    fn substep(&mut self, dt: f32) {
        let gravity = self.gravity;
        for body in self.bodies_mut() {
            if body.is_static {
                continue;
            }
            if body.torque_accumulator != Vec3::ZERO {
                let angular_impulse = body.torque_accumulator * dt;
                body.angular_velocity += body.world_inverse_inertia() * angular_impulse;
            }
            body.linear_velocity += gravity * body.gravity_scale * dt;
            body.linear_velocity /= 1.0 + body.linear_damping * dt;
            body.angular_velocity /= 1.0 + body.angular_damping * dt;
        }

        // Integrate first, then find contacts at the new transforms. If a body
        // crosses into a surface during this substep, it still receives a
        // velocity impulse before positional correction. Solving only before
        // integration can leave a body hovering just above a surface while
        // gravity accumulates without ever being resolved.
        for body in self.bodies_mut() {
            if body.is_static {
                continue;
            }
            body.position += body.linear_velocity * dt;
            integrate_rotation(body, dt);
        }

        self.step_attached_wheels(dt);
        let mut contacts = self.detect_contacts();
        self.initialize_contacts(&mut contacts);
        for _ in 0..self.solver_iterations {
            self.solve_joints(dt);
            for contact in &mut contacts {
                self.solve_contact(contact);
            }
        }

        self.correct_positions(contacts);
    }

    fn initialize_contacts(&self, contacts: &mut [Contact]) {
        for contact in contacts {
            let (a, b) = self.pair(contact.body_a, contact.body_b);
            contact.initial_normal_velocity =
                relative_velocity(a, b, contact.point).dot(contact.normal);
        }
    }

    fn detect_contacts(&mut self) -> Vec<Contact> {
        let pairs = self.broad_phase_pairs();
        let mut result = Vec::new();
        for (i, j) in pairs {
            let (Some(a), Some(b)) = (self.bodies[i].as_ref(), self.bodies[j].as_ref()) else {
                continue;
            };
            if !a.collision_enabled || !b.collision_enabled {
                continue;
            }
            result.extend(collision::detect(a, b));
        }
        result
    }

    /// Build candidate pairs with a spatial hash. The grid is deterministic:
    /// ordered maps and sets preserve body order for the narrow phase and
    /// solver, which makes regression tests reproducible.
    fn broad_phase_pairs(&mut self) -> Vec<(usize, usize)> {
        const MAX_CELLS_PER_BODY: u64 = 64;
        const OVERLAP_EPSILON: f32 = 0.0001;

        #[derive(Clone, Copy)]
        struct Entry {
            index: usize,
            min: Vec3,
            max: Vec3,
            is_static: bool,
        }

        fn overlaps(a: &Entry, b: &Entry) -> bool {
            (a.max.x + OVERLAP_EPSILON) >= b.min.x
                && (b.max.x + OVERLAP_EPSILON) >= a.min.x
                && (a.max.y + OVERLAP_EPSILON) >= b.min.y
                && (b.max.y + OVERLAP_EPSILON) >= a.min.y
                && (a.max.z + OVERLAP_EPSILON) >= b.min.z
                && (b.max.z + OVERLAP_EPSILON) >= a.min.z
        }

        fn insert_pair(
            entries: &[Entry],
            pairs: &mut BTreeSet<(usize, usize)>,
            a: usize,
            b: usize,
        ) {
            if a == b
                || (entries[a].is_static && entries[b].is_static)
                || !overlaps(&entries[a], &entries[b])
            {
                return;
            }
            pairs.insert(if a < b { (a, b) } else { (b, a) });
        }

        let mut entries = Vec::new();
        for (index, body) in self.bodies.iter().enumerate() {
            let Some(body) = body else {
                continue;
            };
            let (min, max) = body.shape.world_aabb(body.position, body.rotation);
            entries.push(Entry {
                index,
                min,
                max,
                is_static: body.is_static,
            });
        }

        let cell_size =
            if self.broad_phase_cell_size.is_finite() && self.broad_phase_cell_size > 0.0 {
                self.broad_phase_cell_size
            } else {
                2.0
            };
        let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        let mut large = Vec::new();
        for (slot, entry) in entries.iter().enumerate() {
            let mut min_cell = [0_i32; 3];
            let mut max_cell = [0_i32; 3];
            let mut cell_count = 1_u64;
            for axis in 0..3 {
                min_cell[axis] = (entry.min[axis] / cell_size).floor() as i32;
                max_cell[axis] = (entry.max[axis] / cell_size).floor() as i32;
                let span = (max_cell[axis] as i64 - min_cell[axis] as i64 + 1).max(0) as u64;
                cell_count = cell_count.saturating_mul(span);
            }
            if cell_count > MAX_CELLS_PER_BODY {
                large.push(slot);
                continue;
            }
            for x in min_cell[0]..=max_cell[0] {
                for y in min_cell[1]..=max_cell[1] {
                    for z in min_cell[2]..=max_cell[2] {
                        grid.entry((x, y, z)).or_default().push(slot);
                    }
                }
            }
        }

        let mut pairs = BTreeSet::new();
        // Large bodies are checked against every other body once. This avoids
        // inserting a huge floor into thousands of grid cells.
        for &slot in &large {
            for other in 0..entries.len() {
                insert_pair(&entries, &mut pairs, slot, other);
            }
        }
        for cell in grid.values() {
            for i in 0..cell.len() {
                for j in i + 1..cell.len() {
                    insert_pair(&entries, &mut pairs, cell[i], cell[j]);
                }
            }
        }
        self.broad_phase_candidate_pairs = pairs.len();
        pairs
            .into_iter()
            .map(|(a, b)| (entries[a].index, entries[b].index))
            .collect()
    }

    fn solve_contact(&mut self, contact: &mut Contact) {
        self.with_pair_mut(contact.body_a, contact.body_b, |a, b| {
            solve_contact(a, b, contact);
        });
    }

    fn solve_joints(&mut self, dt: f32) {
        for index in 0..self.joints.len() {
            let Some(joint) = self.joints[index] else {
                continue;
            };
            self.with_pair_mut(joint.body_a, joint.body_b, |a, b| {
                joint.solve(a, b, dt);
            });
        }
    }

    fn correct_joint_positions(&mut self) -> bool {
        let correction_percent = self.correction_percent;
        let slop = self.contact_slop;
        let mut corrected = false;
        for index in 0..self.joints.len() {
            let Some(joint) = self.joints[index] else {
                continue;
            };
            self.with_pair_mut(joint.body_a, joint.body_b, |a, b| {
                corrected |= joint.correct_position(a, b, correction_percent, slop);
            });
        }
        corrected
    }

    fn correct_positions(&mut self, mut contacts: Vec<Contact>) {
        let contact_slop = self.contact_slop;
        let correction_percent = self.correction_percent;
        let has_joints = self.joints.iter().any(Option::is_some);
        for iteration in 0..self.position_iterations {
            // Keep the original contact-only path unchanged. When joints are
            // present, their correction can move a contact body, so rebuild
            // the manifold before applying contact correction in the same pass.
            let mut corrected = if has_joints {
                self.correct_joint_positions()
            } else {
                false
            };
            if has_joints {
                contacts = self.detect_contacts();
            }
            for contact in &contacts {
                if contact.penetration <= contact_slop {
                    continue;
                }
                self.with_pair_mut(contact.body_a, contact.body_b, |a, b| {
                    let inverse_mass = a.inv_mass + b.inv_mass;
                    if inverse_mass <= 0.0 {
                        return;
                    }
                    let magnitude =
                        (contact.penetration - contact_slop) * correction_percent / inverse_mass;
                    let correction = contact.normal * magnitude;
                    a.position -= correction * a.inv_mass;
                    b.position += correction * b.inv_mass;
                    corrected = true;
                });
            }
            if !corrected {
                break;
            }
            if !has_joints && iteration + 1 < self.position_iterations {
                contacts = self.detect_contacts();
            }
        }
    }

    fn pair(&self, a: BodyId, b: BodyId) -> (&Body, &Body) {
        let a_index = self.index(a).expect("contact body A disappeared");
        let b_index = self.index(b).expect("contact body B disappeared");
        if a_index < b_index {
            let (left, right) = self.bodies.split_at(b_index);
            (
                left[a_index].as_ref().expect("contact body A missing"),
                right[0].as_ref().expect("contact body B missing"),
            )
        } else {
            let (left, right) = self.bodies.split_at(a_index);
            (
                right[0].as_ref().expect("contact body A missing"),
                left[b_index].as_ref().expect("contact body B missing"),
            )
        }
    }

    fn with_pair_mut<R>(
        &mut self,
        a: BodyId,
        b: BodyId,
        f: impl FnOnce(&mut Body, &mut Body) -> R,
    ) -> R {
        let a_index = self.index(a).expect("contact body A disappeared");
        let b_index = self.index(b).expect("contact body B disappeared");
        if a_index < b_index {
            let (left, right) = self.bodies.split_at_mut(b_index);
            f(
                left[a_index].as_mut().expect("contact body A missing"),
                right[0].as_mut().expect("contact body B missing"),
            )
        } else {
            let (left, right) = self.bodies.split_at_mut(a_index);
            f(
                right[0].as_mut().expect("contact body A missing"),
                left[b_index].as_mut().expect("contact body B missing"),
            )
        }
    }
}

fn integrate_rotation(body: &mut Body, dt: f32) {
    let speed = body.angular_velocity.length();
    if speed <= 1.0e-8 {
        return;
    }
    let delta = Quat::from_axis_angle(body.angular_velocity / speed, speed * dt);
    body.rotation = (delta * body.rotation).normalize();
}

fn relative_velocity(a: &Body, b: &Body, point: Vec3) -> Vec3 {
    let velocity_a = a.linear_velocity + a.angular_velocity.cross(point - a.position);
    let velocity_b = b.linear_velocity + b.angular_velocity.cross(point - b.position);
    velocity_b - velocity_a
}

fn solve_contact(a: &mut Body, b: &mut Body, contact: &mut Contact) {
    let r_a = contact.point - a.position;
    let r_b = contact.point - b.position;
    let normal = contact.normal;
    let inv_inertia_a = a.world_inverse_inertia();
    let inv_inertia_b = b.world_inverse_inertia();
    let normal_mass = a.inv_mass
        + b.inv_mass
        + angular_effective_mass(inv_inertia_a, r_a, normal)
        + angular_effective_mass(inv_inertia_b, r_b, normal);
    if normal_mass <= 1.0e-8 {
        return;
    }

    let normal_velocity = relative_velocity(a, b, contact.point).dot(normal);
    let restitution = if contact.initial_normal_velocity < -1.0 {
        contact.restitution
    } else {
        0.0
    };
    let target_velocity = -restitution * contact.initial_normal_velocity;
    let impulse_magnitude = (target_velocity - normal_velocity) / normal_mass;
    let old_impulse = contact.normal_impulse;
    contact.normal_impulse = (old_impulse + impulse_magnitude).max(0.0);
    let delta = contact.normal_impulse - old_impulse;
    apply_impulse(a, b, r_a, r_b, normal * delta, inv_inertia_a, inv_inertia_b);

    // Coulomb friction is solved after the normal impulse and clamped to the
    // accumulated normal impulse, preventing friction from adding energy.
    let relative = relative_velocity(a, b, contact.point);
    let tangent_velocity = relative - normal * relative.dot(normal);
    let tangent_speed = tangent_velocity.length();
    if tangent_speed > 1.0e-5 {
        let tangent = tangent_velocity / tangent_speed;
        let tangent_mass = a.inv_mass
            + b.inv_mass
            + angular_effective_mass(inv_inertia_a, r_a, tangent)
            + angular_effective_mass(inv_inertia_b, r_b, tangent);
        if tangent_mass > 1.0e-8 {
            let maximum = contact.friction * contact.normal_impulse;
            let old_tangent = contact.tangent_impulse;
            let mut new_tangent = old_tangent - tangent * (tangent_speed / tangent_mass);
            if new_tangent.length_squared() > maximum * maximum {
                new_tangent = if maximum > 0.0 {
                    new_tangent.normalize() * maximum
                } else {
                    Vec3::ZERO
                };
            }
            let delta = new_tangent - old_tangent;
            apply_impulse(a, b, r_a, r_b, delta, inv_inertia_a, inv_inertia_b);
            contact.tangent_impulse = new_tangent;
        }
    } else if contact.normal_impulse == 0.0 {
        contact.tangent_impulse = Vec3::ZERO;
    }
}

fn angular_effective_mass(inverse_inertia: Mat3, r: Vec3, direction: Vec3) -> f32 {
    let torque = r.cross(direction);
    direction.dot((inverse_inertia * torque).cross(r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;

    fn dynamic(name: &str, shape: Shape, position: Vec3) -> Body {
        Body::new(name, shape, position, Quat::IDENTITY, 1.0).unwrap()
    }

    fn static_body(name: &str, shape: Shape, position: Vec3) -> Body {
        Body::static_body(name, shape, position, Quat::IDENTITY).unwrap()
    }

    #[test]
    fn sphere_falls_and_rests_on_static_box() {
        let mut world = World::default();
        world
            .spawn(static_body(
                "floor",
                Shape::Box {
                    half_extents: Vec3::new(5.0, 0.5, 5.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
            ))
            .unwrap();
        let sphere = world
            .spawn(dynamic(
                "sphere",
                Shape::Sphere { radius: 0.5 },
                Vec3::new(0.0, 3.0, 0.0),
            ))
            .unwrap();
        for _ in 0..240 {
            world.step(1.0 / 120.0);
        }
        let body = world.get(sphere).unwrap();
        assert!(
            body.position.y > 0.35,
            "fell through floor: {}",
            body.position.y
        );
        assert!(
            body.position.y < 0.65,
            "bounced too high: {}",
            body.position.y
        );
        assert!(
            body.linear_velocity.length() < 0.2,
            "still moving: {:?}",
            body.linear_velocity
        );
    }

    #[test]
    fn horizontal_capsule_rests_on_static_box() {
        let mut world = World::default();
        world
            .spawn(static_body(
                "floor",
                Shape::Box {
                    half_extents: Vec3::new(5.0, 0.5, 5.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
            ))
            .unwrap();
        let capsule = world
            .spawn(
                Body::new(
                    "capsule",
                    Shape::Capsule {
                        radius: 0.4,
                        half_height: 0.8,
                    },
                    Vec3::new(2.2, 4.8, -0.5),
                    Quat::from_xyzw(
                        0.0,
                        0.0,
                        std::f32::consts::FRAC_1_SQRT_2,
                        std::f32::consts::FRAC_1_SQRT_2,
                    ),
                    1.2,
                )
                .unwrap(),
            )
            .unwrap();
        world.get_mut(capsule).unwrap().angular_damping = 0.15;
        world.get_mut(BodyId(0)).unwrap().friction = 0.8;
        for _ in 0..240 {
            world.step(1.0 / 120.0);
        }
        let body = world.get(capsule).unwrap();
        assert!(
            body.position.y > 0.3,
            "capsule fell through: {}",
            body.position.y
        );
        assert!(
            body.linear_velocity.length() < 0.2,
            "capsule still moving: {:?}",
            body.linear_velocity
        );
    }

    #[test]
    fn boxes_stack_without_falling_through_each_other() {
        let mut world = World::default();
        world
            .spawn(static_body(
                "floor",
                Shape::Box {
                    half_extents: Vec3::new(5.0, 0.5, 5.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
            ))
            .unwrap();
        let lower = world
            .spawn(dynamic(
                "lower",
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                Vec3::new(0.0, 0.5, 0.0),
            ))
            .unwrap();
        let upper = world
            .spawn(dynamic(
                "upper",
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                Vec3::new(0.0, 1.6, 0.0),
            ))
            .unwrap();
        for _ in 0..240 {
            world.step(1.0 / 120.0);
        }
        let lower_body = world.get(lower).unwrap();
        let upper_body = world.get(upper).unwrap();
        assert!(lower_body.position.y > 0.35 && lower_body.position.y < 0.7);
        assert!(upper_body.position.y > 1.25 && upper_body.position.y < 1.65);
        assert!(upper_body.position.y - lower_body.position.y > 0.8);
    }

    #[test]
    fn spatial_broad_phase_matches_brute_force_candidates() {
        let mut world = World {
            broad_phase_cell_size: 0.75,
            ..World::default()
        };
        world
            .spawn(static_body(
                "large-floor",
                Shape::Box {
                    half_extents: Vec3::new(20.0, 0.5, 20.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
            ))
            .unwrap();
        for z in 0..4 {
            for x in 0..4 {
                let mut cube = dynamic(
                    "cube",
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                    Vec3::new(x as f32 * 0.8, 0.5 + z as f32 * 0.8, z as f32 * 0.8),
                );
                cube.rotation = Quat::from_rotation_z(x as f32 * 0.17);
                world.spawn(cube).unwrap();
            }
        }
        let removed = world
            .spawn(dynamic(
                "removed",
                Shape::Sphere { radius: 0.5 },
                Vec3::new(1.0, 2.0, 1.0),
            ))
            .unwrap();
        world.remove(removed);
        world
            .spawn(dynamic(
                "cylinder",
                Shape::Cylinder {
                    radius: 0.4,
                    half_height: 0.7,
                },
                Vec3::new(2.0, 1.5, 0.0),
            ))
            .unwrap();

        let actual = world.broad_phase_pairs();
        let mut expected = Vec::new();
        for i in 0..world.bodies.len() {
            let Some(a) = world.bodies[i].as_ref() else {
                continue;
            };
            let (a_min, a_max) = a.shape.world_aabb(a.position, a.rotation);
            for j in i + 1..world.bodies.len() {
                let Some(b) = world.bodies[j].as_ref() else {
                    continue;
                };
                if a.is_static && b.is_static {
                    continue;
                }
                let (b_min, b_max) = b.shape.world_aabb(b.position, b.rotation);
                let overlaps = (a_max.x + 0.0001) >= b_min.x
                    && (b_max.x + 0.0001) >= a_min.x
                    && (a_max.y + 0.0001) >= b_min.y
                    && (b_max.y + 0.0001) >= a_min.y
                    && (a_max.z + 0.0001) >= b_min.z
                    && (b_max.z + 0.0001) >= a_min.z;
                if overlaps {
                    expected.push((i, j));
                }
            }
        }
        assert_eq!(actual, expected);
    }
}
