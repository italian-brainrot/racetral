use glam::{Quat, Vec3};

use crate::Shape;

/// Stable identifier assigned by [`crate::World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyId(pub u64);

impl BodyId {
    pub const INVALID: Self = Self(u64::MAX);

    pub fn get(self) -> u64 {
        self.0
    }
}

/// A rigid body and its physical properties.
///
/// The body origin is its center of mass and the center of its collision
/// shape. Static bodies have zero inverse mass and inverse inertia. Rendering
/// code can read the public transform and velocity fields without owning or
/// modifying the simulation.
#[derive(Clone, Debug)]
pub struct Body {
    pub id: BodyId,
    pub name: String,
    pub shape: Shape,
    pub position: Vec3,
    /// Quaternion in XYZW order, as used by glam and Bevy.
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    /// Angular velocity in world-space radians per second.
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub is_static: bool,
    pub(crate) inv_mass: f32,
    pub(crate) inv_inertia_local: Vec3,
}

impl Body {
    pub fn new(
        name: impl Into<String>,
        shape: Shape,
        position: Vec3,
        rotation: Quat,
        mass: f32,
    ) -> Result<Self, String> {
        shape.validate()?;
        if !position.is_finite() || !rotation.is_finite() {
            return Err("body transform must be finite".into());
        }
        if rotation.length_squared() <= f32::EPSILON {
            return Err("body rotation must be non-zero".into());
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err("dynamic body mass must be finite and greater than zero".into());
        }
        let rotation = rotation.normalize();
        let inv_inertia_local = shape.local_inverse_inertia(mass);
        Ok(Self {
            id: BodyId::INVALID,
            name: name.into(),
            shape,
            position,
            rotation,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass,
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            is_static: false,
            inv_mass: mass.recip(),
            inv_inertia_local,
        })
    }

    pub fn static_body(
        name: impl Into<String>,
        shape: Shape,
        position: Vec3,
        rotation: Quat,
    ) -> Result<Self, String> {
        shape.validate()?;
        if !position.is_finite() || !rotation.is_finite() {
            return Err("body transform must be finite".into());
        }
        if rotation.length_squared() <= f32::EPSILON {
            return Err("body rotation must be non-zero".into());
        }
        Ok(Self {
            id: BodyId::INVALID,
            name: name.into(),
            shape,
            position,
            rotation: rotation.normalize(),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 0.0,
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 0.0,
            is_static: true,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
        })
    }

    pub fn inv_mass(&self) -> f32 {
        self.inv_mass
    }

    pub fn inv_inertia_local(&self) -> Vec3 {
        self.inv_inertia_local
    }

    pub fn set_dynamic_properties(&mut self, mass: f32) -> Result<(), String> {
        if self.is_static {
            return Err("cannot change mass of a static body".into());
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err("dynamic body mass must be finite and greater than zero".into());
        }
        self.mass = mass;
        self.inv_mass = mass.recip();
        self.inv_inertia_local = self.shape.local_inverse_inertia(mass);
        Ok(())
    }

    pub fn set_static(&mut self, is_static: bool) {
        self.is_static = is_static;
        if is_static {
            self.mass = 0.0;
            self.inv_mass = 0.0;
            self.inv_inertia_local = Vec3::ZERO;
            self.linear_velocity = Vec3::ZERO;
            self.angular_velocity = Vec3::ZERO;
        } else {
            if self.mass <= 0.0 {
                self.mass = 1.0;
            }
            self.inv_mass = self.mass.recip();
            self.inv_inertia_local = self.shape.local_inverse_inertia(self.mass);
        }
    }

    pub fn validate_properties(&self) -> Result<(), String> {
        self.shape.validate()?;
        if !self.position.is_finite() || !self.rotation.is_finite() {
            return Err("body transform must be finite".into());
        }
        if self.rotation.length_squared() <= f32::EPSILON {
            return Err("body rotation must be non-zero".into());
        }
        if self.is_static {
            if self.mass != 0.0 || self.inv_mass != 0.0 {
                return Err("static bodies must have zero mass and inverse mass".into());
            }
        } else if !self.mass.is_finite()
            || self.mass <= 0.0
            || !self.inv_mass.is_finite()
            || self.inv_mass <= 0.0
        {
            return Err("dynamic body mass and inverse mass must be positive and finite".into());
        }
        if !self.friction.is_finite() || self.friction < 0.0 {
            return Err("friction must be finite and non-negative".into());
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err("restitution must be between zero and one".into());
        }
        if !self.linear_damping.is_finite()
            || self.linear_damping < 0.0
            || !self.angular_damping.is_finite()
            || self.angular_damping < 0.0
        {
            return Err("damping must be finite and non-negative".into());
        }
        if !self.gravity_scale.is_finite() {
            return Err("gravity scale must be finite".into());
        }
        if !self.linear_velocity.is_finite() || !self.angular_velocity.is_finite() {
            return Err("body velocity must be finite".into());
        }
        Ok(())
    }

    pub(crate) fn world_inverse_inertia(&self) -> glam::Mat3 {
        if self.is_static {
            return glam::Mat3::ZERO;
        }
        let rotation = glam::Mat3::from_quat(self.rotation);
        rotation * glam::Mat3::from_diagonal(self.inv_inertia_local) * rotation.transpose()
    }
}
