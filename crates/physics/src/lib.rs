//! Racetral's renderer-independent rigid-body physics engine.
//!
//! The crate owns simulation state only. Bevy and other frontends can spawn
//! bodies, call [`World::step`] at a fixed timestep, and read body transforms
//! for presentation without sharing mutable simulation data with rendering.

mod body;
mod collision;
mod deformation;
mod joint;
mod shape;
mod world;

pub use body::{Body, BodyId};
pub use deformation::{
    DeformationSettings, DeformationVariant, MeshData, SoftBody, SoftBodyId, SoftBodyStats,
    SoftWheelAttachment, SoftWheelSettings, VertexBinding,
};
pub use joint::RevoluteJointId;
pub use shape::Shape;
pub use world::World;

pub use glam::{Quat, Vec3};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_roundtrip_restores_dynamic_inertia() {
        let mut body = Body::new(
            "roundtrip",
            Shape::Sphere { radius: 1.0 },
            Vec3::ZERO,
            Quat::IDENTITY,
            2.0,
        )
        .unwrap();
        body.set_static(true);
        assert_eq!(body.mass, 0.0);
        assert_eq!(body.inv_mass(), 0.0);
        body.set_static(false);
        assert_eq!(body.mass, 1.0);
        assert_eq!(body.inv_mass(), 1.0);
        assert!(body.inv_inertia_local().is_finite());
    }

    #[test]
    fn ids_remain_stable_after_removal() {
        let mut world = World::default();
        let first = world
            .spawn(
                Body::new(
                    "first",
                    Shape::Sphere { radius: 1.0 },
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    1.0,
                )
                .unwrap(),
            )
            .unwrap();
        let second = world
            .spawn(
                Body::new(
                    "second",
                    Shape::Sphere { radius: 1.0 },
                    Vec3::X * 3.0,
                    Quat::IDENTITY,
                    1.0,
                )
                .unwrap(),
            )
            .unwrap();
        world.remove(first).unwrap();
        assert!(world.get(first).is_none());
        assert_eq!(world.get(second).unwrap().name, "second");
    }
}
