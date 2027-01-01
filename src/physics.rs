use bevy::prelude::*;
use racetral_physics::World;

/// Bevy resource containing the renderer-independent simulation.
///
/// This module is the only application-side owner of the physics world. The
/// rendering module reads snapshots through this resource and never steps it.
#[derive(Resource, Deref, DerefMut, Default)]
pub struct PhysicsWorld(pub World);

pub struct PhysicsPlugin;

impl Plugin for PhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PhysicsWorld>();
    }
}
