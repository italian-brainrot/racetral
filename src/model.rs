//! Synchronous GLB model import for Racetral.
//!
//! The importer keeps rendering concerns out of the asset representation: a
//! [`ModelAsset`] contains ordinary mesh, material, and image data which a
//! renderer can upload when it is ready. Geometry is expressed in the default
//! scene's root coordinate system, including all ancestor node transforms.
//!
//! The normal loading path uses [`gltf::import`]. A small amount of raw GLB
//! JSON is also read for node/material metadata. This keeps `extras.part_role`
//! and names available even when the optional `gltf` `extras` and `names`
//! features are not enabled, and lets the embedded-only fallback avoid reading
//! external image URIs. No rendering or window system is required.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

// Bevy re-exports glam's math types. Using its Mat4/Mat3 avoids adding a
// second, potentially different glam dependency just for the importer; these
// are the same math types used by racetral-physics in this workspace.
use bevy::math::{Mat3, Mat4};
use racetral_physics::{MeshData, Vec3};
use serde_json::Value;

/// A decoded, renderer-ready image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelImage {
    pub width: u32,
    pub height: u32,
    /// Pixels in row-major RGBA8 order.
    pub rgba: Vec<u8>,
}

/// The alpha behavior of a glTF material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelAlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// Renderer-friendly metallic/roughness material data.
///
/// The image is reference counted so materials which share a glTF texture do
/// not each own a second copy of its pixels. Cloning a material is cheap with
/// respect to image data.
#[derive(Clone, Debug)]
pub struct ModelMaterial {
    /// Stable glTF material index. Names are not unique and must not be used
    /// as renderer cache/group identity.
    pub index: Option<usize>,
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub alpha_mode: ModelAlphaMode,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
    pub base_color_image: Option<Arc<ModelImage>>,
}

impl Default for ModelMaterial {
    fn default() -> Self {
        Self {
            index: None,
            name: "Default".into(),
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            alpha_mode: ModelAlphaMode::Opaque,
            alpha_cutoff: None,
            double_sided: false,
            base_color_image: None,
        }
    }
}

/// One glTF mesh primitive, transformed into asset-root coordinates.
#[derive(Clone, Debug)]
pub struct ModelPart {
    /// The source node name. Multiple primitives from one node have the same
    /// name; use `node_index` and `primitive_index` to distinguish them.
    pub node_name: String,
    /// `extras.part_role` from the node, mesh, or primitive, inherited from
    /// the nearest annotated ancestor when none is present on the part. It is
    /// empty when no role was supplied.
    pub role: String,
    pub node_index: usize,
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub mesh: MeshData,
    /// One normal per vertex, transformed with the inverse-transpose matrix.
    pub normals: Vec<Vec3>,
    /// TEXCOORD_0, one UV per vertex. Missing UVs are filled with `[0, 0]`.
    pub uvs: Vec<[f32; 2]>,
    pub material: ModelMaterial,
    /// Whether this part is a candidate for soft-body deformation.
    ///
    /// This is true for `deformable_*` and `soft_tire` roles. If an asset has
    /// no such role at all, body/chassis/hood-like parts are marked as a
    /// documented fallback instead of wheels and detail parts.
    pub deformable: bool,
}

impl ModelPart {
    /// Identify parts which the importer considers soft/deformable.
    pub fn is_soft_part(&self) -> bool {
        self.deformable
    }

    /// Identify an explicitly authored soft tire, as opposed to a fallback
    /// body panel or another deformable part.
    pub fn is_soft_tire(&self) -> bool {
        self.role == "soft_tire"
    }
}

/// A complete imported model.
#[derive(Clone, Debug)]
pub struct ModelAsset {
    pub id: String,
    pub parts: Vec<ModelPart>,
}

impl ModelAsset {
    /// Aggregate root-local bounds of all parts.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut result: Option<(Vec3, Vec3)> = None;
        for part in &self.parts {
            let Some((minimum, maximum)) = part.mesh.bounds() else {
                continue;
            };
            result = Some(match result {
                Some((old_minimum, old_maximum)) => {
                    (old_minimum.min(minimum), old_maximum.max(maximum))
                }
                None => (minimum, maximum),
            });
        }
        result
    }

    /// Aggregate root-local dimensions, if the asset has any geometry.
    pub fn dimensions(&self) -> Option<Vec3> {
        self.bounds().map(|(minimum, maximum)| maximum - minimum)
    }

    /// Iterate over parts selected for deformation/soft-body treatment.
    pub fn deformable_parts(&self) -> impl Iterator<Item = &ModelPart> {
        self.parts.iter().filter(|part| part.deformable)
    }

    /// Alias for [`ModelAsset::deformable_parts`] for callers which think in
    /// terms of soft parts rather than the deformation flag.
    pub fn soft_parts(&self) -> impl Iterator<Item = &ModelPart> {
        self.deformable_parts()
    }
}

/// A synchronous, lazily populated model library.
#[derive(Debug)]
pub struct ModelLibrary {
    pub root: PathBuf,
    /// Successfully loaded assets, keyed by the ID without the `.glb` suffix.
    pub assets: HashMap<String, ModelAsset>,
}

impl ModelLibrary {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            assets: HashMap::new(),
        }
    }

    /// Load and cache `<root>/<id>.glb`.
    ///
    /// Loading is synchronous. Failed loads are not cached, so a caller can
    /// fix an asset and retry without reconstructing the library.
    pub fn load(&mut self, id: &str) -> Result<&ModelAsset, String> {
        if self.assets.contains_key(id) {
            return Ok(self
                .assets
                .get(id)
                .expect("asset presence was checked immediately before"));
        }

        let path = self.root.join(format!("{id}.glb"));
        let asset = load_model(path, id)?;
        self.assets.insert(id.to_owned(), asset);
        Ok(self
            .assets
            .get(id)
            .expect("the asset was inserted immediately before this lookup"))
    }

    /// Return an already loaded asset without performing I/O.
    pub fn get(&self, id: &str) -> Option<&ModelAsset> {
        self.assets.get(id)
    }

    /// IDs of loaded assets and `.glb` files currently present in `root`.
    ///
    /// Files are scanned without loading their contents. An unreadable or
    /// missing root simply leaves the loaded IDs available.
    pub fn available_ids(&self) -> Vec<String> {
        let mut ids: HashSet<String> = self.assets.keys().cloned().collect();
        if let Ok(entries) = fs::read_dir(&self.root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(id) = path.file_stem().and_then(|stem| stem.to_str()).filter(|_| {
                    path.extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
                }) {
                    ids.insert(id.to_owned());
                }
            }
        }
        let mut ids: Vec<String> = ids.into_iter().collect();
        ids.sort();
        ids
    }

    /// IDs which have already been loaded, sorted for deterministic display.
    pub fn loaded_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.assets.keys().cloned().collect();
        ids.sort();
        ids
    }
}

/// Import one GLB file into a [`ModelAsset`].
///
/// This is the non-caching counterpart to [`ModelLibrary::load`]. The `id` is
/// metadata only; the library normally supplies the GLB file stem as the ID.
pub fn load_model(path: impl AsRef<Path>, id: impl Into<String>) -> Result<ModelAsset, String> {
    let path = path.as_ref();
    let id = id.into();
    let metadata = RawMetadata::read(path)?;
    let mut imported = import_document(path, &metadata)?;
    build_asset(
        id,
        &imported.document,
        &imported.buffers,
        &mut imported.images,
        &metadata,
    )
    .map_err(|error| format!("{}: {error}", path.display()))
}

// ---------------------------------------------------------------------------
// Raw GLB metadata

#[derive(Clone, Debug, Default)]
struct RawNode {
    name: Option<String>,
    part_role: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct RawMaterial {
    name: Option<String>,
    base_color_image: Option<usize>,
}

#[derive(Debug, Default)]
struct RawMetadata {
    nodes: Vec<RawNode>,
    materials: Vec<RawMaterial>,
    primitive_roles: HashMap<(usize, usize), String>,
    has_external_images: bool,
}

impl RawMetadata {
    fn read(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|error| format!("could not read '{}': {error}", path.display()))?;
        // Use glTF's own GLB chunk parser rather than maintaining a second
        // binary container parser. The JSON Value is owned, so the file buffer
        // can be released as soon as this function returns.
        let glb = gltf::Glb::from_slice(&bytes)
            .map_err(|error| format!("could not parse '{}': {error}", path.display()))?;
        let value: Value = serde_json::from_slice(glb.json.as_ref()).map_err(|error| {
            format!("could not parse GLB JSON in '{}': {error}", path.display())
        })?;

        let nodes = value
            .get("nodes")
            .and_then(Value::as_array)
            .map(|nodes| {
                nodes
                    .iter()
                    .map(|node| RawNode {
                        name: node.get("name").and_then(Value::as_str).map(str::to_owned),
                        part_role: node
                            .get("extras")
                            .and_then(|extras| extras.get("part_role"))
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    })
                    .collect()
            })
            .unwrap_or_default();

        let primitive_roles = value
            .get("meshes")
            .and_then(Value::as_array)
            .map(|meshes| {
                let mut roles = HashMap::new();
                for (mesh_index, mesh) in meshes.iter().enumerate() {
                    let mesh_role = mesh
                        .get("extras")
                        .and_then(|extras| extras.get("part_role"))
                        .and_then(Value::as_str);
                    if let Some(primitives) = mesh.get("primitives").and_then(Value::as_array) {
                        for (primitive_index, primitive) in primitives.iter().enumerate() {
                            let role = primitive
                                .get("extras")
                                .and_then(|extras| extras.get("part_role"))
                                .and_then(Value::as_str)
                                .or(mesh_role);
                            if let Some(role) = role {
                                roles.insert((mesh_index, primitive_index), role.to_owned());
                            }
                        }
                    }
                }
                roles
            })
            .unwrap_or_default();

        let textures = value.get("textures").and_then(Value::as_array);
        let materials = value
            .get("materials")
            .and_then(Value::as_array)
            .map(|materials| {
                materials
                    .iter()
                    .map(|material| {
                        let base_color_image = textures.and_then(|textures| {
                            material
                                .get("pbrMetallicRoughness")
                                .and_then(|pbr| pbr.get("baseColorTexture"))
                                .and_then(|texture| texture.get("index"))
                                .and_then(Value::as_u64)
                                .and_then(|index| {
                                    usize::try_from(index)
                                        .ok()
                                        .and_then(|index| textures.get(index))
                                })
                                .and_then(|texture| texture.get("source"))
                                .and_then(Value::as_u64)
                                .and_then(|source| usize::try_from(source).ok())
                        });
                        RawMaterial {
                            name: material
                                .get("name")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            base_color_image,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let has_external_images = value
            .get("images")
            .and_then(Value::as_array)
            .map(|images| {
                images.iter().any(|image| {
                    if image.get("bufferView").and_then(Value::as_u64).is_some() {
                        return false;
                    }
                    match image.get("uri").and_then(Value::as_str) {
                        Some(uri) => !is_data_uri(uri),
                        None => true,
                    }
                })
            })
            .unwrap_or(false);

        Ok(Self {
            nodes,
            materials,
            primitive_roles,
            has_external_images,
        })
    }
}

fn is_data_uri(uri: &str) -> bool {
    uri.get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
}

// ---------------------------------------------------------------------------
// glTF loading and embedded-image fallback

struct ImportedGltf {
    document: gltf::Document,
    buffers: Vec<gltf::buffer::Data>,
    /// `None` represents an image which was not embedded or could not be
    /// decoded. Materials then retain their base-color factor.
    images: Vec<Option<gltf::image::Data>>,
}

fn import_document(path: &Path, metadata: &RawMetadata) -> Result<ImportedGltf, String> {
    // Do not let gltf::import resolve an external image before we have a chance
    // to skip it. Data URIs are embedded and are safe to import.
    if metadata.has_external_images {
        return import_embedded_only(path).map_err(|error| {
            format!(
                "could not import '{}' with embedded images only: {error}",
                path.display()
            )
        });
    }

    match gltf::import(path) {
        Ok((document, buffers, images)) => Ok(ImportedGltf {
            document,
            buffers,
            images: images.into_iter().map(Some).collect(),
        }),
        Err(import_error) => {
            // gltf::import decodes every image eagerly. Retry with per-image
            // decoding so one bad embedded texture does not invalidate all
            // otherwise usable geometry and materials.
            import_embedded_only(path).map_err(|fallback_error| {
                format!(
                    "could not import '{}': {import_error}; embedded-image fallback failed: {fallback_error}",
                    path.display()
                )
            })
        }
    }
}

fn import_embedded_only(path: &Path) -> Result<ImportedGltf, String> {
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path)
        .map_err(|error| format!("could not open '{}': {error}", path.display()))?;
    let base = path.parent().unwrap_or_else(|| Path::new("./"));
    let buffers = gltf::import_buffers(&document, Some(base), blob)
        .map_err(|error| format!("could not import buffers for '{}': {error}", path.display()))?;

    let images = document
        .images()
        .map(|image| {
            let source = image.source();
            let embedded = match &source {
                gltf::image::Source::View { .. } => true,
                gltf::image::Source::Uri { uri, .. } => is_data_uri(uri),
            };
            if !embedded {
                return None;
            }
            // Decode each image independently. In particular, do not use
            // gltf::import_images here: one malformed image would otherwise
            // discard all images and make factor fallback impossible.
            gltf::image::Data::from_source(source, Some(base), &buffers).ok()
        })
        .collect();

    Ok(ImportedGltf {
        document,
        buffers,
        images,
    })
}

// ---------------------------------------------------------------------------
// Asset construction

#[derive(Clone, Copy, Default)]
struct FallbackContext {
    body: bool,
    rigid: bool,
}

impl FallbackContext {
    fn for_node(name: &str, role: &str, parent: Self) -> Self {
        let name = name.to_ascii_lowercase();
        let role = role.to_ascii_lowercase();
        let rigid_keyword = [
            "wheel",
            "tire",
            "tyre",
            "tread",
            "detail",
            "interior",
            "propeller",
            "axle",
            "hub",
            "spoke",
        ]
        .iter()
        .any(|keyword| name.contains(keyword) || role.contains(keyword));
        let body_keyword = [
            "body", "chassis", "hood", "bonnet", "fuselage", "wing", "canopy", "shell", "cowl",
            "fender",
        ]
        .iter()
        .any(|keyword| name.contains(keyword) || role.contains(keyword));

        Self {
            body: parent.body || body_keyword,
            rigid: parent.rigid || rigid_keyword,
        }
    }

    fn fallback_candidate(self) -> bool {
        self.body && !self.rigid
    }
}

struct AssetBuilder<'a> {
    buffers: &'a [gltf::buffer::Data],
    images: &'a mut [Option<gltf::image::Data>],
    raw: &'a RawMetadata,
    default_material: ModelMaterial,
    material_cache: HashMap<usize, ModelMaterial>,
    image_cache: HashMap<usize, Option<Arc<ModelImage>>>,
    parts: Vec<ModelPart>,
    fallback_candidates: Vec<bool>,
}

impl<'a> AssetBuilder<'a> {
    fn visit_node(
        &mut self,
        node: gltf::Node<'a>,
        parent_transform: Mat4,
        inherited_role: &str,
        inherited_fallback: FallbackContext,
        ancestors: &mut HashSet<usize>,
    ) -> Result<(), String> {
        let node_index = node.index();
        if !ancestors.insert(node_index) {
            return Err(format!(
                "node hierarchy contains a cycle at node {node_index}"
            ));
        }

        let raw_node = self.raw.nodes.get(node_index).cloned();
        let node_name = raw_node
            .as_ref()
            .and_then(|raw| raw.name.clone())
            .unwrap_or_else(|| format!("node_{node_index}"));
        let own_role = raw_node
            .as_ref()
            .and_then(|raw| raw.part_role.clone())
            .unwrap_or_default();
        let role = if own_role.is_empty() {
            inherited_role.to_owned()
        } else {
            own_role
        };

        // gltf stores matrices in column-major order, exactly as glam's
        // from_cols_array_2d expects. Parent * local gives the full hierarchy
        // transform, including a transform on the scene root itself.
        let local_matrix = node.transform().matrix();
        let local_transform = Mat4::from_cols_array_2d(&local_matrix);
        let world_transform = parent_transform * local_transform;
        if !world_transform
            .to_cols_array()
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(format!(
                "node '{node_name}' has a non-finite hierarchy transform"
            ));
        }
        let fallback = FallbackContext::for_node(&node_name, &role, inherited_fallback);

        if let Some(mesh) = node.mesh() {
            let mesh_index = mesh.index();
            for primitive in mesh.primitives() {
                let primitive_index = primitive.index();
                let primitive_role = self
                    .raw
                    .primitive_roles
                    .get(&(mesh_index, primitive_index))
                    .cloned()
                    .unwrap_or_else(|| role.clone());
                let part = self.make_part(
                    primitive,
                    &node_name,
                    node_index,
                    mesh_index,
                    &primitive_role,
                    world_transform,
                )?;
                let part_fallback = if primitive_role == role {
                    fallback
                } else {
                    FallbackContext::for_node(
                        &node_name,
                        &primitive_role,
                        FallbackContext {
                            body: fallback.body,
                            rigid: fallback.rigid,
                        },
                    )
                };
                self.parts.push(part);
                self.fallback_candidates
                    .push(part_fallback.fallback_candidate());
            }
        }

        for child in node.children() {
            self.visit_node(child, world_transform, &role, fallback, ancestors)?;
        }
        ancestors.remove(&node_index);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn make_part(
        &mut self,
        primitive: gltf::Primitive<'a>,
        node_name: &str,
        node_index: usize,
        mesh_index: usize,
        role: &str,
        world_transform: Mat4,
    ) -> Result<ModelPart, String> {
        let primitive_index = primitive.index();
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Err(part_error(
                node_name,
                primitive_index,
                "only triangle primitives are supported",
            ));
        }
        let buffers = self.buffers;
        let reader = primitive
            .reader(move |buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));

        let position_accessor = primitive
            .get(&gltf::Semantic::Positions)
            .ok_or_else(|| part_error(node_name, primitive_index, "missing POSITION"))?;
        if position_accessor.data_type() != gltf::accessor::DataType::F32
            || position_accessor.dimensions() != gltf::accessor::Dimensions::Vec3
        {
            return Err(part_error(
                node_name,
                primitive_index,
                "POSITION must be an F32 Vec3 accessor",
            ));
        }
        let vertex_count = position_accessor.count();
        if vertex_count == 0 {
            return Err(part_error(
                node_name,
                primitive_index,
                "POSITION accessor is empty",
            ));
        }
        if vertex_count > u32::MAX as usize {
            return Err(part_error(
                node_name,
                primitive_index,
                "too many vertices for u32 indices",
            ));
        }

        let position_values = reader
            .read_positions()
            .ok_or_else(|| part_error(node_name, primitive_index, "could not read POSITION"))?;
        let mut vertices = Vec::with_capacity(vertex_count);
        for position in position_values {
            let position = Vec3::new(position[0], position[1], position[2]);
            if !position.is_finite() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "POSITION contains a non-finite value",
                ));
            }
            let transformed = world_transform.transform_point3(position);
            if !transformed.is_finite() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "POSITION became non-finite after transformation",
                ));
            }
            vertices.push(transformed);
        }
        if vertices.len() != vertex_count {
            return Err(part_error(
                node_name,
                primitive_index,
                "POSITION accessor ended before its declared count",
            ));
        }

        let normal_accessor = primitive.get(&gltf::Semantic::Normals);
        let normal_matrix = if normal_accessor.is_some() {
            let matrix = Mat3::from_mat4(world_transform).inverse().transpose();
            if !matrix.is_finite() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "node hierarchy has a singular normal transform",
                ));
            }
            matrix
        } else {
            Mat3::IDENTITY
        };

        let normals = if let Some(accessor) = normal_accessor {
            if accessor.count() != vertices.len() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "NORMAL count does not match POSITION count",
                ));
            }
            if accessor.dimensions() != gltf::accessor::Dimensions::Vec3 {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "NORMAL must be a Vec3 accessor",
                ));
            }
            let values = match accessor.data_type() {
                gltf::accessor::DataType::F32 => read_normal_values::<f32>(accessor, buffers),
                gltf::accessor::DataType::I8 => read_normal_values::<i8>(accessor, buffers),
                gltf::accessor::DataType::U8 => read_normal_values::<u8>(accessor, buffers),
                gltf::accessor::DataType::I16 => read_normal_values::<i16>(accessor, buffers),
                gltf::accessor::DataType::U16 => read_normal_values::<u16>(accessor, buffers),
                _ => Err("NORMAL has an unsupported component type"),
            }
            .map_err(|error| part_error(node_name, primitive_index, error))?;
            let mut result = Vec::with_capacity(vertices.len());
            for normal in values {
                let normal = Vec3::new(normal[0], normal[1], normal[2]);
                if !normal.is_finite() {
                    return Err(part_error(
                        node_name,
                        primitive_index,
                        "NORMAL contains a non-finite value",
                    ));
                }
                let transformed = normal_matrix * normal;
                let length = transformed.length();
                let transformed = if length > 0.0 {
                    transformed / length
                } else {
                    transformed
                };
                if !transformed.is_finite() {
                    return Err(part_error(
                        node_name,
                        primitive_index,
                        "NORMAL became non-finite after transformation",
                    ));
                }
                result.push(transformed);
            }
            if result.len() != vertices.len() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "NORMAL accessor ended before its declared count",
                ));
            }
            result
        } else {
            // Keep the renderer-facing arrays aligned even for minimal glTF
            // meshes which omit normals. Existing normals are never replaced.
            vec![Vec3::ZERO; vertices.len()]
        };

        let uv_accessor = primitive.get(&gltf::Semantic::TexCoords(0));
        let uvs = if let Some(accessor) = uv_accessor {
            if accessor.count() != vertices.len() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "TEXCOORD_0 count does not match POSITION count",
                ));
            }
            if accessor.dimensions() != gltf::accessor::Dimensions::Vec2 {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "TEXCOORD_0 must be a Vec2 accessor",
                ));
            }
            let normalized = accessor.normalized();
            let values = reader.read_tex_coords(0).ok_or_else(|| {
                part_error(node_name, primitive_index, "could not read TEXCOORD_0")
            })?;
            let mut result = Vec::with_capacity(vertices.len());
            match values {
                gltf::mesh::util::ReadTexCoords::U8(values) => {
                    let divisor = if normalized { 255.0 } else { 1.0 };
                    for uv in values {
                        result.push([uv[0] as f32 / divisor, uv[1] as f32 / divisor]);
                    }
                }
                gltf::mesh::util::ReadTexCoords::U16(values) => {
                    let divisor = if normalized { 65_535.0 } else { 1.0 };
                    for uv in values {
                        result.push([uv[0] as f32 / divisor, uv[1] as f32 / divisor]);
                    }
                }
                gltf::mesh::util::ReadTexCoords::F32(values) => {
                    result.extend(values);
                }
            }
            if result.len() != vertices.len() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "TEXCOORD_0 accessor ended before its declared count",
                ));
            }
            result
        } else {
            vec![[0.0; 2]; vertices.len()]
        };
        if uvs
            .iter()
            .any(|uv| !uv[0].is_finite() || !uv[1].is_finite())
        {
            return Err(part_error(
                node_name,
                primitive_index,
                "TEXCOORD_0 contains a non-finite value",
            ));
        }

        let indices = if let Some(accessor) = primitive.indices() {
            if accessor.count() == 0 {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "index accessor is empty",
                ));
            }
            let values = reader
                .read_indices()
                .ok_or_else(|| part_error(node_name, primitive_index, "could not read indices"))?;
            let mut result = Vec::with_capacity(accessor.count());
            match values {
                gltf::mesh::util::ReadIndices::U8(values) => {
                    result.extend(values.map(|value| value as u32));
                }
                gltf::mesh::util::ReadIndices::U16(values) => {
                    result.extend(values.map(|value| value as u32));
                }
                gltf::mesh::util::ReadIndices::U32(values) => result.extend(values),
            }
            if result.len() != accessor.count() {
                return Err(part_error(
                    node_name,
                    primitive_index,
                    "index accessor ended before its declared count",
                ));
            }
            result
        } else {
            let mut result = Vec::with_capacity(vertices.len());
            for index in 0..vertices.len() {
                result.push(u32::try_from(index).map_err(|_| {
                    part_error(node_name, primitive_index, "vertex index does not fit u32")
                })?);
            }
            result
        };

        if indices.len() % 3 != 0 {
            return Err(part_error(
                node_name,
                primitive_index,
                "triangle index count is not divisible by three",
            ));
        }
        if indices
            .iter()
            .any(|index| *index as usize >= vertices.len())
        {
            return Err(part_error(
                node_name,
                primitive_index,
                "triangle index is out of bounds",
            ));
        }
        let triangles = (0..indices.len() / 3)
            .map(|triangle| {
                let offset = triangle * 3;
                [indices[offset], indices[offset + 1], indices[offset + 2]]
            })
            .collect();
        let mesh = MeshData {
            vertices,
            triangles,
        };
        mesh.validate()
            .map_err(|error| part_error(node_name, primitive_index, error))?;

        let material = self.material_for(primitive.material());
        Ok(ModelPart {
            node_name: node_name.to_owned(),
            role: role.to_owned(),
            node_index,
            mesh_index,
            primitive_index,
            mesh,
            normals,
            uvs,
            material,
            deformable: is_explicit_soft_role(role),
        })
    }

    fn material_for(&mut self, material: gltf::Material<'a>) -> ModelMaterial {
        let Some(index) = material.index() else {
            return self.default_material.clone();
        };
        if let Some(cached) = self.material_cache.get(&index) {
            return cached.clone();
        }
        let converted = self.convert_material(material, index);
        self.material_cache.insert(index, converted.clone());
        converted
    }

    fn convert_material(
        &mut self,
        material: gltf::Material<'a>,
        material_index: usize,
    ) -> ModelMaterial {
        let (base_color, metallic, roughness) = {
            let pbr = material.pbr_metallic_roughness();
            (
                pbr.base_color_factor(),
                pbr.metallic_factor(),
                pbr.roughness_factor(),
            )
        };
        let alpha_mode = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => ModelAlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => ModelAlphaMode::Mask,
            gltf::material::AlphaMode::Blend => ModelAlphaMode::Blend,
        };
        let name = self
            .raw
            .materials
            .get(material_index)
            .and_then(|raw| raw.name.clone())
            .unwrap_or_else(|| format!("material_{material_index}"));
        let base_color_image = self
            .raw
            .materials
            .get(material_index)
            .and_then(|raw| raw.base_color_image)
            .and_then(|image_index| self.image_for(image_index));

        ModelMaterial {
            index: Some(material_index),
            name,
            base_color,
            metallic,
            roughness,
            alpha_mode,
            alpha_cutoff: material.alpha_cutoff(),
            double_sided: material.double_sided(),
            base_color_image,
        }
    }

    fn image_for(&mut self, image_index: usize) -> Option<Arc<ModelImage>> {
        if let Some(cached) = self.image_cache.get(&image_index) {
            return cached.clone();
        }
        // Consume the imported allocation instead of cloning it. The cache
        // retains the only RGBA copy shared by all materials using this image.
        let converted = self
            .images
            .get_mut(image_index)
            .and_then(Option::take)
            .and_then(model_image_from_data)
            .map(Arc::new);
        self.image_cache.insert(image_index, converted.clone());
        converted
    }
}

fn build_asset<'a>(
    id: String,
    document: &'a gltf::Document,
    buffers: &'a [gltf::buffer::Data],
    images: &'a mut [Option<gltf::image::Data>],
    raw: &'a RawMetadata,
) -> Result<ModelAsset, String> {
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or_else(|| "GLB does not contain a scene".to_owned())?;
    let mut builder = AssetBuilder {
        buffers,
        images,
        raw,
        default_material: ModelMaterial::default(),
        material_cache: HashMap::new(),
        image_cache: HashMap::new(),
        parts: Vec::new(),
        fallback_candidates: Vec::new(),
    };
    let mut ancestors = HashSet::new();
    for root in scene.nodes() {
        builder.visit_node(
            root,
            Mat4::IDENTITY,
            "",
            FallbackContext::default(),
            &mut ancestors,
        )?;
    }

    let has_explicit_soft_parts = builder
        .parts
        .iter()
        .any(|part| is_explicit_soft_role(&part.role));
    if !has_explicit_soft_parts {
        // Some older assets did not annotate their soft body panels. Use a
        // conservative name/role fallback only when no explicit soft part was
        // found, so wheels and details are never selected by this fallback.
        for (part, candidate) in builder
            .parts
            .iter_mut()
            .zip(builder.fallback_candidates.iter())
        {
            if *candidate {
                part.deformable = true;
            }
        }
    }

    Ok(ModelAsset {
        id,
        parts: builder.parts,
    })
}

/// Component conversion for glTF's normalized integer normal accessors.
trait NormalComponent: gltf::accessor::util::Item + Copy {
    fn to_normal(self, normalized: bool) -> f32;
}

impl NormalComponent for f32 {
    fn to_normal(self, _normalized: bool) -> f32 {
        self
    }
}

impl NormalComponent for i8 {
    fn to_normal(self, normalized: bool) -> f32 {
        if normalized {
            (self as f32 / 127.0).max(-1.0)
        } else {
            self as f32
        }
    }
}

impl NormalComponent for u8 {
    fn to_normal(self, normalized: bool) -> f32 {
        if normalized {
            self as f32 / 255.0
        } else {
            self as f32
        }
    }
}

impl NormalComponent for i16 {
    fn to_normal(self, normalized: bool) -> f32 {
        if normalized {
            (self as f32 / 32_767.0).max(-1.0)
        } else {
            self as f32
        }
    }
}

impl NormalComponent for u16 {
    fn to_normal(self, normalized: bool) -> f32 {
        if normalized {
            self as f32 / 65_535.0
        } else {
            self as f32
        }
    }
}

fn read_normal_values<T>(
    accessor: gltf::Accessor<'_>,
    buffers: &[gltf::buffer::Data],
) -> Result<Vec<[f32; 3]>, &'static str>
where
    T: NormalComponent,
{
    let get_buffer_data =
        |buffer: gltf::Buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice());
    let normalized = accessor.normalized();
    let values = gltf::accessor::Iter::<[T; 3]>::new(accessor, get_buffer_data)
        .ok_or("could not read NORMAL")?;
    Ok(values
        .map(|value| {
            [
                value[0].to_normal(normalized),
                value[1].to_normal(normalized),
                value[2].to_normal(normalized),
            ]
        })
        .collect())
}

fn is_explicit_soft_role(role: &str) -> bool {
    role.starts_with("deformable_") || role == "soft_tire"
}

fn part_error(node_name: &str, primitive_index: usize, message: impl Into<String>) -> String {
    format!(
        "node '{node_name}' primitive {primitive_index}: {}",
        message.into()
    )
}

// ---------------------------------------------------------------------------
// Imported image conversion

#[derive(Clone, Copy)]
enum SampleKind {
    U8,
    U16,
    F32,
}

/// Convert gltf's already-decoded image allocation to RGBA8 without cloning
/// the common RGBA8 case. The input is consumed so the original pixel buffer
/// can be reused when no conversion is necessary.
fn model_image_from_data(data: gltf::image::Data) -> Option<ModelImage> {
    let gltf::image::Data {
        pixels,
        format,
        width,
        height,
    } = data;
    let pixel_count = (width as usize).checked_mul(height as usize)?;
    let (channels, sample_size, sample_kind): (usize, usize, SampleKind) = match format {
        gltf::image::Format::R8 => (1, 1, SampleKind::U8),
        gltf::image::Format::R8G8 => (2, 1, SampleKind::U8),
        gltf::image::Format::R8G8B8 => (3, 1, SampleKind::U8),
        gltf::image::Format::R8G8B8A8 => (4, 1, SampleKind::U8),
        gltf::image::Format::R16 => (1, 2, SampleKind::U16),
        gltf::image::Format::R16G16 => (2, 2, SampleKind::U16),
        gltf::image::Format::R16G16B16 => (3, 2, SampleKind::U16),
        gltf::image::Format::R16G16B16A16 => (4, 2, SampleKind::U16),
        gltf::image::Format::R32G32B32FLOAT => (3, 4, SampleKind::F32),
        gltf::image::Format::R32G32B32A32FLOAT => (4, 4, SampleKind::F32),
    };
    let pixel_size = channels.checked_mul(sample_size)?;
    let expected_length = pixel_count.checked_mul(pixel_size)?;
    if pixels.len() != expected_length {
        return None;
    }

    // This is by far the most common imported format and needs no new pixel
    // allocation at all.
    if matches!(format, gltf::image::Format::R8G8B8A8) {
        return Some(ModelImage {
            width,
            height,
            rgba: pixels,
        });
    }

    let rgba_length = pixel_count.checked_mul(4)?;
    let mut rgba = Vec::with_capacity(rgba_length);
    for pixel in pixels.chunks_exact(pixel_size) {
        let mut samples = [0_u8; 4];
        for (channel, sample) in samples.iter_mut().enumerate().take(channels) {
            let offset = channel * sample_size;
            *sample = match sample_kind {
                SampleKind::U8 => pixel[offset],
                SampleKind::U16 => {
                    // gltf's Data comes from image::DynamicImage::into_bytes,
                    // which exposes native-endian typed samples.
                    let value = u16::from_ne_bytes([pixel[offset], pixel[offset + 1]]);
                    // This is the same high-byte reduction used by image's
                    // 16-bit to 8-bit conversion.
                    (value >> 8) as u8
                }
                SampleKind::F32 => {
                    let value = f32::from_ne_bytes([
                        pixel[offset],
                        pixel[offset + 1],
                        pixel[offset + 2],
                        pixel[offset + 3],
                    ]);
                    if !value.is_finite() {
                        return None;
                    }
                    (value.clamp(0.0, 1.0) * 255.0).round() as u8
                }
            };
        }
        let converted = match channels {
            1 => [samples[0], samples[0], samples[0], 255],
            2 => [samples[0], samples[0], samples[0], samples[1]],
            3 => [samples[0], samples[1], samples[2], 255],
            4 => [samples[0], samples[1], samples[2], samples[3]],
            _ => return None,
        };
        rgba.extend_from_slice(&converted);
    }
    if rgba.len() != rgba_length {
        return None;
    }

    Some(ModelImage {
        width,
        height,
        rgba,
    })
}
