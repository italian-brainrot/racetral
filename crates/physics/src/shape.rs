use glam::{Mat3, Quat, Vec3};

/// A convex collision shape, expressed in a body's local coordinates.
///
/// Capsules and cylinders use the local Y axis. A capsule's `half_height`
/// excludes its hemispherical caps; a cylinder's `half_height` is half of its
/// total height, including the flat end caps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Box { half_extents: Vec3 },
    Sphere { radius: f32 },
    Capsule { radius: f32, half_height: f32 },
    Cylinder { radius: f32, half_height: f32 },
}

impl Shape {
    pub fn box_with_half_extents(half_extents: Vec3) -> Result<Self, String> {
        let shape = Self::Box { half_extents };
        shape.validate()?;
        Ok(shape)
    }

    pub fn sphere(radius: f32) -> Result<Self, String> {
        let shape = Self::Sphere { radius };
        shape.validate()?;
        Ok(shape)
    }

    pub fn capsule(radius: f32, half_height: f32) -> Result<Self, String> {
        let shape = Self::Capsule {
            radius,
            half_height,
        };
        shape.validate()?;
        Ok(shape)
    }

    pub fn cylinder(radius: f32, half_height: f32) -> Result<Self, String> {
        let shape = Self::Cylinder {
            radius,
            half_height,
        };
        shape.validate()?;
        Ok(shape)
    }

    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Box { half_extents } => {
                if !half_extents.is_finite() || half_extents.min_element() <= 0.0 {
                    return Err("box half extents must be finite and greater than zero".into());
                }
            }
            Self::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err("sphere radius must be finite and greater than zero".into());
                }
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                if !radius.is_finite()
                    || radius <= 0.0
                    || !half_height.is_finite()
                    || half_height < 0.0
                {
                    return Err(
                        "capsule radius must be positive and half height must be non-negative"
                            .into(),
                    );
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !radius.is_finite()
                    || radius <= 0.0
                    || !half_height.is_finite()
                    || half_height <= 0.0
                {
                    return Err(
                        "cylinder radius and half height must be finite and greater than zero"
                            .into(),
                    );
                }
            }
        }
        Ok(())
    }

    /// Radius of a sphere centered at the body origin that contains the shape.
    pub fn bounding_radius(&self) -> f32 {
        match *self {
            Self::Box { half_extents } => half_extents.length(),
            Self::Sphere { radius } => radius,
            Self::Capsule {
                radius,
                half_height,
            } => half_height + radius,
            Self::Cylinder {
                radius,
                half_height,
            } => (radius * radius + half_height * half_height).sqrt(),
        }
    }

    /// A conservative world-space AABB for broad-phase pair culling.
    pub fn world_aabb(&self, position: Vec3, rotation: Quat) -> (Vec3, Vec3) {
        let half = match *self {
            Self::Box { half_extents } => {
                let matrix = Mat3::from_quat(rotation);
                let mut result = Vec3::ZERO;
                for row in 0..3 {
                    result[row] = (0..3)
                        .map(|column| half_extents[column] * matrix.col(column)[row].abs())
                        .sum();
                }
                result
            }
            Self::Sphere { radius } => Vec3::splat(radius),
            Self::Capsule {
                radius,
                half_height,
            } => {
                let axis = rotation * Vec3::Y;
                axis.abs() * half_height + Vec3::splat(radius)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let axis = rotation * Vec3::Y;
                // Project the two circular caps and the cylindrical side onto
                // each world axis. This is tighter than a bounding sphere and
                // remains conservative for arbitrary orientations.
                axis.abs() * half_height
                    + Vec3::new(
                        radius * (1.0 - axis.x * axis.x).max(0.0).sqrt(),
                        radius * (1.0 - axis.y * axis.y).max(0.0).sqrt(),
                        radius * (1.0 - axis.z * axis.z).max(0.0).sqrt(),
                    )
            }
        };
        (position - half, position + half)
    }

    /// Local-space diagonal inverse inertia for a solid body of the given mass.
    /// Capsule inertia is approximated by its bounding box for this first
    /// solver; the collision shape itself remains an exact capsule for the
    /// sphere and segment collision routines. Cylinders use their exact solid
    /// inertia tensor.
    pub(crate) fn local_inverse_inertia(&self, mass: f32) -> Vec3 {
        if mass <= 0.0 {
            return Vec3::ZERO;
        }
        let inertia = match *self {
            Self::Box { half_extents } => {
                let x = mass * (half_extents.y * half_extents.y + half_extents.z * half_extents.z)
                    / 3.0;
                let y = mass * (half_extents.x * half_extents.x + half_extents.z * half_extents.z)
                    / 3.0;
                let z = mass * (half_extents.x * half_extents.x + half_extents.y * half_extents.y)
                    / 3.0;
                Vec3::new(x, y, z)
            }
            Self::Sphere { radius } => {
                let value = 2.0 * mass * radius * radius / 5.0;
                Vec3::splat(value)
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let hx = radius;
                let hy = half_height + radius;
                let hz = radius;
                Vec3::new(
                    mass * (hy * hy + hz * hz) / 3.0,
                    mass * (hx * hx + hz * hz) / 3.0,
                    mass * (hx * hx + hy * hy) / 3.0,
                )
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let radial = mass * (radius * radius / 4.0 + half_height * half_height / 3.0);
                let axial = mass * radius * radius / 2.0;
                Vec3::new(radial, axial, radial)
            }
        };
        Vec3::new(
            if inertia.x > 0.0 {
                inertia.x.recip()
            } else {
                0.0
            },
            if inertia.y > 0.0 {
                inertia.y.recip()
            } else {
                0.0
            },
            if inertia.z > 0.0 {
                inertia.z.recip()
            } else {
                0.0
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_dimensions() {
        assert!(Shape::sphere(0.0).is_err());
        assert!(Shape::capsule(1.0, -0.1).is_err());
        assert!(Shape::cylinder(1.0, 0.0).is_err());
        assert!(Shape::box_with_half_extents(Vec3::splat(-1.0)).is_err());
    }

    #[test]
    fn rotated_box_aabb_contains_all_corners() {
        let shape = Shape::Box {
            half_extents: Vec3::new(1.0, 2.0, 3.0),
        };
        let rotation = Quat::from_rotation_z(0.7);
        let (min, max) = shape.world_aabb(Vec3::ZERO, rotation);
        for x in [-1.0, 1.0] {
            for y in [-2.0, 2.0] {
                for z in [-3.0, 3.0] {
                    let point = rotation * Vec3::new(x, y, z);
                    assert!(point.cmpge(min).all());
                    assert!(point.cmple(max).all());
                }
            }
        }
    }
}
