use glam::{Mat3, Quat, Vec3};

use crate::{Body, BodyId, body::apply_impulse};

/// Stable identifier assigned by [`crate::World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevoluteJointId(pub u64);

impl RevoluteJointId {
    pub const INVALID: Self = Self(u64::MAX);

    pub fn get(self) -> u64 {
        self.0
    }
}

/// A revolute connection between two rigid bodies.
///
/// The two anchor points are coincident and the two axle axes are aligned.
/// Translation and the two non-axle rotational degrees of freedom are
/// constrained; rotation around the axle remains free. Anchors and axes are
/// expressed in each body's local coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RevoluteJoint {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub anchor_a_local: Vec3,
    pub anchor_b_local: Vec3,
    pub axis_a_local: Vec3,
    pub axis_b_local: Vec3,
}

impl RevoluteJoint {
    pub fn new(
        a: &Body,
        b: &Body,
        anchor_a_local: Vec3,
        anchor_b_local: Vec3,
        axis_a_local: Vec3,
        axis_b_local: Vec3,
    ) -> Result<Self, String> {
        if !anchor_a_local.is_finite()
            || !anchor_b_local.is_finite()
            || !axis_a_local.is_finite()
            || !axis_b_local.is_finite()
        {
            return Err("revolute joint anchors and axes must be finite".into());
        }
        if axis_a_local.length_squared() <= f32::EPSILON
            || axis_b_local.length_squared() <= f32::EPSILON
        {
            return Err("revolute joint axle axes must be non-zero".into());
        }
        let axis_a_local = axis_a_local.normalize();
        let axis_b_local = axis_b_local.normalize();
        let axis_a = a.rotation * axis_a_local;
        let axis_b = b.rotation * axis_b_local;
        if axis_a.dot(axis_b) < 1.0 - 1.0e-4 {
            return Err("revolute joint axle axes must be aligned at creation".into());
        }
        Ok(Self {
            body_a: a.id,
            body_b: b.id,
            anchor_a_local,
            anchor_b_local,
            axis_a_local,
            axis_b_local,
        })
    }

    fn anchors(&self, a: &Body, b: &Body) -> (Vec3, Vec3) {
        (
            a.position + a.rotation * self.anchor_a_local,
            b.position + b.rotation * self.anchor_b_local,
        )
    }

    fn axis_a(&self, a: &Body) -> Vec3 {
        (a.rotation * self.axis_a_local).normalize()
    }

    fn axis_b(&self, b: &Body) -> Vec3 {
        (b.rotation * self.axis_b_local).normalize()
    }

    /// Solve the five constrained degrees of freedom for one solver pass.
    /// The axial component of relative angular velocity is deliberately not
    /// constrained, which is what lets a driven wheel spin freely.
    pub fn solve(&self, a: &mut Body, b: &mut Body, dt: f32) {
        if a.is_static && b.is_static {
            return;
        }
        let inv_inertia_a = a.world_inverse_inertia();
        let inv_inertia_b = b.world_inverse_inertia();
        let (anchor_a, anchor_b) = self.anchors(a, b);
        let r_a = anchor_a - a.position;
        let r_b = anchor_b - b.position;

        // A small Baumgarte bias removes integration drift between positional
        // correction passes without turning the rigid joint into a suspension.
        let linear_bias = (0.2 / dt.max(1.0e-5)).min(2.0);
        let position_error = anchor_b - anchor_a;
        let target_velocity = -position_error * linear_bias;
        let relative_velocity = point_velocity(b, r_b) - point_velocity(a, r_a);
        let rhs = target_velocity - relative_velocity;
        let inverse_mass_sum = a.inv_mass + b.inv_mass;
        let mut columns = [Vec3::ZERO; 3];
        for (index, direction) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            let angular_a = (inv_inertia_a * r_a.cross(direction)).cross(r_a);
            let angular_b = (inv_inertia_b * r_b.cross(direction)).cross(r_b);
            columns[index] = direction * inverse_mass_sum + angular_a + angular_b;
        }
        let effective_mass = Mat3::from_cols(columns[0], columns[1], columns[2]);
        if let Some(inverse) = effective_mass.try_inverse()
            && let impulse = inverse * rhs
            && impulse.is_finite()
        {
            apply_impulse(a, b, r_a, r_b, impulse, inv_inertia_a, inv_inertia_b);
        }

        // Lock only the two rotational degrees of freedom perpendicular to
        // the axle. A two-by-two solve avoids applying a spurious motor torque
        // along the free spin axis.
        let axis_a = self.axis_a(a);
        let axis_b = self.axis_b(b);
        let axis_sum = axis_a + axis_b;
        let axis = if axis_sum.length_squared() > f32::EPSILON {
            axis_sum.normalize()
        } else {
            axis_a
        };
        let (u, v) = perpendicular_basis(axis);
        let inverse_inertia_sum = inv_inertia_a + inv_inertia_b;
        let k00 = u.dot(inverse_inertia_sum * u);
        let k01 = u.dot(inverse_inertia_sum * v);
        let k11 = v.dot(inverse_inertia_sum * v);
        let determinant = k00 * k11 - k01 * k01;
        if determinant.abs() > 1.0e-8 {
            let relative_angular_velocity = b.angular_velocity - a.angular_velocity;
            let axial_velocity = axis * relative_angular_velocity.dot(axis);
            let current_perpendicular = relative_angular_velocity - axial_velocity;
            let axis_error = axis_b - axis_a;
            let angular_bias = (0.2 / dt.max(1.0e-5)).min(20.0);
            let target_perpendicular = -axis.cross(axis_error) * angular_bias;
            let angular_rhs = target_perpendicular - current_perpendicular;
            let rhs_u = angular_rhs.dot(u);
            let rhs_v = angular_rhs.dot(v);
            let impulse_u = (rhs_u * k11 - k01 * rhs_v) / determinant;
            let impulse_v = (k00 * rhs_v - k01 * rhs_u) / determinant;
            let impulse = u * impulse_u + v * impulse_v;
            if impulse.is_finite() {
                a.angular_velocity -= inv_inertia_a * impulse;
                b.angular_velocity += inv_inertia_b * impulse;
            }
        }
    }

    /// Correct anchor and axle drift after velocity solving. Rotation is
    /// distributed by inverse inertia; spin around the axle is untouched when
    /// the axes are already aligned.
    pub fn correct_position(
        &self,
        a: &mut Body,
        b: &mut Body,
        correction_percent: f32,
        slop: f32,
    ) -> bool {
        let mut corrected = false;
        let (anchor_a, anchor_b) = self.anchors(a, b);
        let position_error = anchor_b - anchor_a;
        let inverse_mass_sum = a.inv_mass + b.inv_mass;
        if position_error.length() > slop && inverse_mass_sum > 1.0e-8 {
            let correction = position_error * (correction_percent / inverse_mass_sum);
            a.position += correction * a.inv_mass;
            b.position -= correction * b.inv_mass;
            corrected = true;
        }

        let axis_a = self.axis_a(a);
        let axis_b = self.axis_b(b);
        let cross = axis_b.cross(axis_a);
        let sine = cross.length();
        let cosine = axis_b.dot(axis_a).clamp(-1.0, 1.0);
        if sine > 1.0e-5 || cosine < 0.0 {
            let helper = if axis_b.abs().dot(Vec3::Z) < 0.9 {
                Vec3::Z
            } else {
                Vec3::X
            };
            let rotation_axis = if sine > 1.0e-5 {
                cross / sine
            } else {
                axis_b.cross(helper).normalize()
            };
            let angle = sine.atan2(cosine);
            let inverse_inertia_a = a.inv_inertia_local.max_element();
            let inverse_inertia_b = b.inv_inertia_local.max_element();
            let inverse_inertia_sum = inverse_inertia_a + inverse_inertia_b;
            if inverse_inertia_sum > 1.0e-8 {
                let angle_a = angle * correction_percent * inverse_inertia_a / inverse_inertia_sum;
                let angle_b = angle * correction_percent * inverse_inertia_b / inverse_inertia_sum;
                a.rotation =
                    (Quat::from_axis_angle(rotation_axis, -angle_a) * a.rotation).normalize();
                b.rotation =
                    (Quat::from_axis_angle(rotation_axis, angle_b) * b.rotation).normalize();
                corrected = true;
            }
        }
        corrected
    }
}

fn point_velocity(body: &Body, offset: Vec3) -> Vec3 {
    body.linear_velocity + body.angular_velocity.cross(offset)
}

fn perpendicular_basis(axis: Vec3) -> (Vec3, Vec3) {
    let helper = if axis.abs().dot(Vec3::Z) < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u).normalize();
    (u, v)
}
