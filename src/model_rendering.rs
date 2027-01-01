//! Bevy presentation for synchronous, physics-owned deformable GLB models.
//!
//! The simulation remains the source of truth. Imported primitives are grouped
//! by material into a small number of private render meshes. Each render vertex
//! stores its index in the combined simulation mesh, so UV seams and material
//! boundaries survive while positions follow the soft-body bindings.

use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    image::ImageSampler,
    material::AlphaMode,
    mesh::{Indices, PrimitiveTopology},
    pbr::StandardMaterial,
    prelude::*,
    render::render_resource::{Extent3d, Face, TextureDimension, TextureFormat},
};
use racetral_physics::SoftBodyId;

use crate::{
    model::{ModelAlphaMode, ModelAsset, ModelImage, ModelMaterial},
    physics::{ModelAssets, ModelInstances, PhysicsWorld},
};

/// Rendering-only spawn command. The harness fills part ranges into the
/// combined simulation mesh so primitive materials and UV seams are retained.
#[derive(Message, Debug, Clone)]
pub struct SpawnModelVisual {
    pub instance_id: u64,
    pub model: String,
    pub soft_body: SoftBodyId,
    pub parts: Vec<ModelPartVisualSpawn>,
}

#[derive(Clone, Debug)]
pub struct ModelPartVisualSpawn {
    pub part_index: usize,
    pub vertex_offset: usize,
    pub vertex_count: usize,
}

#[derive(Component, Debug)]
struct ModelMeshVisual {
    instance_id: u64,
    soft_body: SoftBodyId,
    soft_name: String,
    /// Combined-simulation vertex index for each local render vertex.
    vertex_map: Vec<u32>,
}

#[derive(Resource, Default)]
struct ModelRenderCache {
    images: HashMap<String, Handle<Image>>,
    materials: HashMap<String, Handle<StandardMaterial>>,
}

pub struct ModelRenderingPlugin;

impl Plugin for ModelRenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ModelRenderCache>().add_systems(
            PostUpdate,
            (
                spawn_model_visuals,
                remove_missing_model_visuals,
                sync_model_visuals,
            )
                .chain(),
        );
    }
}

struct RenderGroup {
    material: ModelMaterial,
    vertex_map: Vec<u32>,
    uvs: Vec<[f32; 2]>,
    triangles: Vec<[u32; 3]>,
    local_indices: HashMap<u32, u32>,
}

impl RenderGroup {
    fn new(material: ModelMaterial) -> Self {
        Self {
            material,
            vertex_map: Vec::new(),
            uvs: Vec::new(),
            triangles: Vec::new(),
            local_indices: HashMap::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_model_visuals(
    mut commands: Commands,
    mut events: MessageReader<SpawnModelVisual>,
    assets: Res<ModelAssets>,
    instances: Res<ModelInstances>,
    physics: Res<PhysicsWorld>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut cache: ResMut<ModelRenderCache>,
) {
    for event in events.read() {
        let Some(info) = instances.get(event.instance_id).cloned() else {
            continue;
        };
        if info.soft_body != event.soft_body {
            continue;
        }
        let Some(asset) = assets.0.get(&event.model) else {
            continue;
        };
        let Some(body) = physics.get_soft(event.soft_body) else {
            continue;
        };
        let positions = body.render_positions();
        let groups = build_render_groups(asset, &event.parts, positions.len());
        for group in groups {
            let end_check = group
                .vertex_map
                .iter()
                .all(|index| (*index as usize) < positions.len());
            if !end_check || group.uvs.len() != group.vertex_map.len() {
                continue;
            }
            let world_positions = group
                .vertex_map
                .iter()
                .map(|index| positions[*index as usize].to_array())
                .collect::<Vec<_>>();
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, world_positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, group.uvs);
            mesh.insert_indices(Indices::U32(
                group
                    .triangles
                    .iter()
                    .flat_map(|triangle| triangle.iter().copied())
                    .collect(),
            ));
            // Normals are recomputed from deformed triangle geometry. This
            // also accounts for the initial root rotation and node transforms.
            let _ = mesh.try_compute_normals();
            let material_key = format!("{}:{}", event.model, material_cache_key(&group.material));
            let material = if let Some(handle) = cache.materials.get(&material_key) {
                handle.clone()
            } else {
                let handle = model_material(
                    &event.model,
                    &group.material,
                    &mut images,
                    &mut materials,
                    &mut cache,
                );
                cache.materials.insert(material_key, handle.clone());
                handle
            };
            commands.spawn((
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(material),
                ModelMeshVisual {
                    instance_id: event.instance_id,
                    soft_body: event.soft_body,
                    soft_name: info.soft_name.clone(),
                    vertex_map: group.vertex_map,
                },
                Transform::IDENTITY,
                NoFrustumCulling,
            ));
        }
    }
}

/// Group primitives by material without changing their triangle order within
/// each group. The map back to the combined soft-body mesh is the only
/// per-frame deformation indirection required by the renderer.
fn build_render_groups(
    asset: &ModelAsset,
    parts: &[ModelPartVisualSpawn],
    combined_vertex_count: usize,
) -> Vec<RenderGroup> {
    let mut groups: Vec<RenderGroup> = Vec::new();
    let mut group_indices: HashMap<String, usize> = HashMap::new();
    for spawn in parts {
        let Some(part) = asset.parts.get(spawn.part_index) else {
            continue;
        };
        if spawn.vertex_count != part.mesh.vertices.len()
            || spawn.vertex_offset.saturating_add(spawn.vertex_count) > combined_vertex_count
        {
            continue;
        }
        let material_key = material_cache_key(&part.material);
        let group_index = *group_indices.entry(material_key).or_insert_with(|| {
            groups.push(RenderGroup::new(part.material.clone()));
            groups.len() - 1
        });
        let group = &mut groups[group_index];
        let mut part_map = vec![0_u32; part.mesh.vertices.len()];
        for (local_index, uv) in part.uvs.iter().copied().enumerate() {
            let global = (spawn.vertex_offset + local_index) as u32;
            let local = if let Some(local) = group.local_indices.get(&global) {
                *local
            } else {
                let local = group.vertex_map.len() as u32;
                group.vertex_map.push(global);
                group.uvs.push(uv);
                group.local_indices.insert(global, local);
                local
            };
            part_map[local_index] = local;
        }
        for triangle in &part.mesh.triangles {
            group.triangles.push([
                part_map[triangle[0] as usize],
                part_map[triangle[1] as usize],
                part_map[triangle[2] as usize],
            ]);
        }
    }
    groups
}

fn material_cache_key(material: &ModelMaterial) -> String {
    material
        .index
        .map(|index| format!("index:{index}"))
        .unwrap_or_else(|| format!("name:{}", material.name))
}

fn model_material(
    model: &str,
    material: &ModelMaterial,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cache: &mut ModelRenderCache,
) -> Handle<StandardMaterial> {
    let base_color_texture = material.base_color_image.as_ref().map(|image| {
        let key = format!("{}:{}:base", model, material_cache_key(material));
        if let Some(handle) = cache.images.get(&key) {
            return handle.clone();
        }
        let handle = images.add(model_image(image));
        cache.images.insert(key, handle.clone());
        handle
    });
    let alpha_mode = match material.alpha_mode {
        ModelAlphaMode::Opaque => AlphaMode::Opaque,
        ModelAlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff.unwrap_or(0.5)),
        ModelAlphaMode::Blend => AlphaMode::Blend,
    };
    materials.add(StandardMaterial {
        base_color: Color::srgba(
            material.base_color[0],
            material.base_color[1],
            material.base_color[2],
            material.base_color[3],
        ),
        base_color_texture,
        metallic: material.metallic,
        perceptual_roughness: material.roughness,
        double_sided: material.double_sided,
        cull_mode: if material.double_sided {
            None
        } else {
            Some(Face::Back)
        },
        alpha_mode,
        ..default()
    })
}

fn model_image(image: &ModelImage) -> Image {
    let mut result = Image::new(
        Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        image.rgba.clone(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    result.sampler = ImageSampler::linear();
    result
}

fn remove_missing_model_visuals(
    mut commands: Commands,
    mut instances: ResMut<ModelInstances>,
    physics: Res<PhysicsWorld>,
    query: Query<(Entity, &ModelMeshVisual)>,
) {
    let stale = instances
        .instances
        .iter()
        .filter(|(_, info)| {
            physics
                .get_soft(info.soft_body)
                .is_none_or(|body| body.name != info.soft_name)
        })
        .map(|(id, _)| *id)
        .collect::<Vec<_>>();
    for id in stale {
        instances.instances.remove(&id);
    }
    for (entity, visual) in &query {
        let valid = instances.get(visual.instance_id).is_some_and(|info| {
            info.soft_body == visual.soft_body && info.soft_name == visual.soft_name
        }) && physics
            .get_soft(visual.soft_body)
            .is_some_and(|body| body.name == visual.soft_name);
        if !valid {
            commands.entity(entity).despawn();
        }
    }
}

fn sync_model_visuals(
    physics: Res<PhysicsWorld>,
    instances: Res<ModelInstances>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut query: Query<(&ModelMeshVisual, &Mesh3d)>,
) {
    // A model usually has a handful of material groups. Compute its bound
    // positions once per frame rather than once per group.
    let mut position_cache: HashMap<SoftBodyId, Vec<Vec3>> = HashMap::new();
    for (visual, mesh_handle) in &mut query {
        let Some(body) = physics.get_soft(visual.soft_body) else {
            continue;
        };
        if body.name != visual.soft_name
            || !instances.get(visual.instance_id).is_some_and(|info| {
                info.soft_body == visual.soft_body && info.soft_name == visual.soft_name
            })
        {
            continue;
        }
        let positions = position_cache
            .entry(visual.soft_body)
            .or_insert_with(|| body.render_positions());
        let Some(mut mesh) = meshes.get_mut(mesh_handle.0.id()) else {
            continue;
        };
        let values = visual
            .vertex_map
            .iter()
            .filter_map(|index| positions.get(*index as usize))
            .map(|position| position.to_array())
            .collect::<Vec<_>>();
        if values.len() == visual.vertex_map.len()
            && mesh
                .try_insert_attribute(Mesh::ATTRIBUTE_POSITION, values)
                .is_ok()
            && physics.tick.is_multiple_of(4)
        {
            // Normal recomputation is more expensive than the position
            // upload. Refresh it at 15 Hz at a 60 Hz simulation rate;
            // positions still update every tick and spawn normals are valid.
            let _ = mesh.try_compute_normals();
        }
    }
}
