use std::{collections::HashMap, path::PathBuf};

use bevy::prelude::*;
use racetral_physics::{SoftBody, SoftBodyId, World};

use crate::model::ModelLibrary;

/// Bevy resource containing the renderer-independent simulation.
///
/// This module is the only application-side owner of the physics world. The
/// rendering module reads snapshots through this resource and never steps it.
#[derive(Resource, Deref, DerefMut, Default)]
pub struct PhysicsWorld(pub World);

/// Lazy, synchronous GLB library used by both physics-only scenarios and the
/// renderer. Loading is deliberately independent of Bevy's asynchronous glTF
/// scene spawner so headless physics tests have exactly the same assets.
#[derive(Resource, Default)]
pub struct DeformationTemplates {
    /// Rest-pose prototypes keyed by model, selected parts, and the two
    /// layout-affecting settings. Solver settings are copied per instance.
    pub templates: HashMap<String, SoftBody>,
}

#[derive(Resource)]
pub struct ModelAssets(pub ModelLibrary, pub DeformationTemplates);

impl Default for ModelAssets {
    fn default() -> Self {
        Self(
            ModelLibrary::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/models")),
            DeformationTemplates::default(),
        )
    }
}

#[derive(Clone, Debug)]
pub struct ModelInstanceInfo {
    pub model: String,
    pub soft_body: SoftBodyId,
    /// Name of the soft body. The name check prevents a cleared world with
    /// reused numeric IDs from accidentally keeping an old visual alive.
    pub soft_name: String,
}

/// Stable visual instance IDs are never reused, even after a scenario clear.
/// This makes renderer reconciliation safe when rigid and soft IDs restart.
#[derive(Resource, Default)]
pub struct ModelInstances {
    next_id: u64,
    pub instances: HashMap<u64, ModelInstanceInfo>,
}

impl ModelInstances {
    pub fn insert(&mut self, model: String, soft_body: SoftBodyId, soft_name: String) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.instances.insert(
            id,
            ModelInstanceInfo {
                model,
                soft_body,
                soft_name,
            },
        );
        id
    }

    pub fn clear(&mut self) {
        self.instances.clear();
        // Keep next_id monotonically increasing across clears.
    }

    pub fn get(&self, id: u64) -> Option<&ModelInstanceInfo> {
        self.instances.get(&id)
    }
}

pub struct PhysicsPlugin;

impl Plugin for PhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PhysicsWorld>()
            .init_resource::<ModelAssets>()
            .init_resource::<ModelInstances>();
    }
}
