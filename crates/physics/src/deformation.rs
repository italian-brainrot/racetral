//! Renderer-independent soft-body deformation.
//!
//! The module deliberately owns simulation state only.  A renderer can read
//! [`SoftBody::render_positions`] and [`SoftBody::current_collision_mesh`]
//! without sharing a mesh or a graphics API with the physics code.
//!
//! # Solver approximations
//!
//! * [`DeformationVariant::VbdMesh`] divides the particle layout into local
//!   tetrahedral vertex blocks.  Each block performs bounded local
//!   Gauss--Seidel elastic edge updates.  Contacts accumulate nonnegative scalar
//!   multipliers and use positional projection.  This is an AVBD-inspired
//!   approximation, not AVBD's complete line-search/block solver.
//! * [`DeformationVariant::ParticleXpbd`] solves surface-biased particle
//!   distance constraints with an XPBD-style Lagrange-multiplier recurrence
//!   and normalized dimensionless compliance. It is intended for surfaces,
//!   sheets, and open assets; it is not a physical-unit XPBD contact solver.
//! * [`DeformationVariant::ShapeMatching`] fits rigid rotation/translation
//!   goals to global and local particle clusters with bounded corrections.
//!   A separate least-squares affine map transports approximate vertex
//!   bindings, including rank-deficient flattened configurations.
//!
//! VBD, XPBD, and shape matching are the influences behind the three paths.
//! AGIPC is a possible future solver-acceleration work item; it is not
//! implemented here.  No current tetrahedron volume is inverted or used as a
//! hard minimum-volume constraint, and no logarithmic volume term is used.
//!
//! # Sampling and limitations
//!
//! Particles are sampled on a physical-spacing lattice anchored to the input
//! bounds.  Closed meshes receive ray-tested interior samples and projected
//! surface samples.  Open meshes, and meshes with open seams, use projected
//! surface samples instead.  This makes the layout independent of the number
//! of input triangles, up to floating-point and the `max_particles` cap.
//! Render and collision vertices use normalized affine/barycentric bindings
//! over at most four nearby particles, preferring nonnegative weights. A
//! triangle BVH is shared by layout queries, and a spatial particle grid bounds
//! the affine candidate search. An inverse-distance fallback with a rest
//! correction handles vertices outside the local particle span. Exact local
//! barycentric bindings follow affine deformation (including flattening);
//! approximate fallback offsets use a body-wide least-squares affine map.
//!
//! Dense source meshes receive a deterministic physical-grid collision LOD
//! (configurable with [`SoftBody::set_collision_vertex_limit`]). Every vertex
//! in that actual collision mesh is contacted, while
//! [`SoftBody::render_positions`] retains every source/UV vertex and
//! [`SoftBody::current_render_mesh`] exposes the full deformed render mesh.
//! [`SoftBody::current_collision_mesh`] returns the deformed physics LOD, not
//! an uncontacted subset of the render mesh. The LOD is an approximation and
//! can remove small details; point contacts can still miss triangle interiors.
//!
//! The core does not implement self-collision or continuous collision for
//! every curved shape. Rigid bodies are immutable inputs to
//! [`SoftBody::step`], so ordinary soft-body contacts treat dynamic bodies as
//! moving/kinematic obstacles; their velocities participate in contact
//! friction. Attached soft wheels are the deliberate exception:
//! [`crate::World`] steps their mutable carrier and applies equal-and-opposite
//! impulses to dynamic contact obstacles. Box and sphere sweeps are included to
//! reduce tunnelling, while capsule and cylinder contacts are discrete
//! approximations. Pinned (`is_static`) soft bodies have
//! zero inverse mass and are not moved by solvers/contacts, but explicit
//! authoring commands can still deform them for deterministic scenes.

use std::{
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
};

use glam::{Mat3, Quat, Vec3};

use crate::{Body, BodyId, Shape};

mod wheel;

const EPSILON: f32 = 1.0e-6;
const MAX_BINDING_PARTICLES: usize = 4;
const MAX_SUBSTEPS: u32 = 32;
const MAX_ITERATIONS: usize = 32;
const DEFAULT_COLLISION_VERTEX_LIMIT: usize = 4_096;
const MAX_COLLISION_LOD_ATTEMPTS: usize = 16;
const BVH_LEAF_SIZE: usize = 8;
const BVH_STACK_CAPACITY: usize = 128;
const MAX_GRID_RANGE: i32 = 64;
static NEXT_SOFT_BODY_ID: AtomicU64 = AtomicU64::new(1);

fn normalized_rotation(rotation: Quat) -> Option<Quat> {
    let length_squared = rotation.length_squared();
    if !rotation.is_finite() || !length_squared.is_finite() || length_squared <= EPSILON {
        return None;
    }
    let normalized = rotation.normalize();
    normalized.is_finite().then_some(normalized)
}

/// A triangle mesh in a local, renderer-independent coordinate system.
///
/// Degenerate triangles are allowed by [`MeshData::validate`]; the sampling
/// code handles them through edge/point fallbacks.  At least one non-degenerate
/// triangle is needed for a useful soft body, but validation itself only checks
/// finite coordinates and valid indices.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl MeshData {
    /// Check finite vertices and triangle indices.
    pub fn validate(&self) -> Result<(), String> {
        if self.vertices.iter().any(|vertex| !vertex.is_finite()) {
            return Err("mesh vertices must be finite".into());
        }
        for triangle in &self.triangles {
            if triangle
                .iter()
                .any(|index| *index as usize >= self.vertices.len())
            {
                return Err("mesh triangle index is out of bounds".into());
            }
        }
        Ok(())
    }

    /// Return the local-space minimum and maximum, or `None` for an empty or
    /// non-finite mesh.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.vertices.first()?;
        if !first.is_finite() {
            return None;
        }
        let mut minimum = first;
        let mut maximum = first;
        for &vertex in &self.vertices[1..] {
            if !vertex.is_finite() {
                return None;
            }
            minimum = minimum.min(vertex);
            maximum = maximum.max(vertex);
        }
        Some((minimum, maximum))
    }

    /// Alias for [`MeshData::bounds`].
    pub fn aabb(&self) -> Option<(Vec3, Vec3)> {
        self.bounds()
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.triangles.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

/// The deformation algorithm used by a [`SoftBody`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeformationVariant {
    #[default]
    VbdMesh,
    ParticleXpbd,
    ShapeMatching,
}

/// Physical sampling and solver controls.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DeformationSettings {
    /// Desired distance between neighboring particles, in mesh units.
    pub target_spacing: f32,
    /// Hard upper bound on the generated particle count.
    pub max_particles: usize,
    /// Gauss--Seidel/XPBD/cluster iterations per substep.
    pub iterations: usize,
    /// Number of integration substeps per [`SoftBody::step`] call.
    pub substeps: u32,
    /// Dimensionless elastic stiffness; zero disables elastic constraints and
    /// one is the stiffest setting.  Values above one are clamped by solvers.
    pub stiffness: f32,
    /// Velocity damping rate per second.
    pub damping: f32,
    /// Enable rigid-body contact projection and friction.
    pub collision_enabled: bool,
    /// Vertex budget for the automatically generated physics collision LOD.
    /// Zero keeps the mesh available for export but disables binding contacts;
    /// particle contacts remain active. The full render mesh is never decimated.
    pub collision_vertex_limit: usize,
}

impl Default for DeformationSettings {
    fn default() -> Self {
        Self {
            target_spacing: 0.25,
            max_particles: 2_048,
            iterations: 6,
            substeps: 2,
            stiffness: 1.0,
            damping: 0.05,
            collision_enabled: true,
            collision_vertex_limit: DEFAULT_COLLISION_VERTEX_LIMIT,
        }
    }
}

/// Coarse radial layout and contact controls for a soft wheel attached to a
/// rigid carrier body. The carrier owns the wheel's mass and inertia; these
/// particles describe deformation only and must not be counted as a second
/// rigid body.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SoftWheelSettings {
    /// Number of tread samples around the circumference.
    pub radial_segments: usize,
    /// Number of axial rows. Three rows give a coarse wide-wheel deformation
    /// while keeping contact and elastic work small.
    pub width_rows: usize,
    /// Contact skin in mesh units.
    pub contact_skin: f32,
    /// Maximum radial/axial particle displacement as a fraction of radius.
    /// Zero keeps the tread at its rest shape.
    pub max_deflection_ratio: f32,
    /// Rest-shape recovery rate in inverse seconds.
    pub recovery_rate: f32,
    /// Normal spring stiffness per contacted tread sample, in N/m. Several
    /// samples form a patch; their forces add together.
    pub contact_stiffness: f32,
    /// Normal damper ratio relative to critical damping for the patch's
    /// effective mass. Values near one suppress impact bounce.
    pub contact_damping_ratio: f32,
    /// Additional inverse-mass compliance at a tire contact, relative to the
    /// carrier inverse mass. Larger values make friction response softer.
    pub contact_compliance: f32,
    /// Fraction of a positional contact correction applied per pass.
    pub positional_correction: f32,
}

impl Default for SoftWheelSettings {
    fn default() -> Self {
        Self {
            radial_segments: 32,
            width_rows: 3,
            contact_skin: 0.002,
            max_deflection_ratio: 0.35,
            recovery_rate: 8.0,
            contact_stiffness: 500.0,
            contact_damping_ratio: 1.0,
            contact_compliance: 0.25,
            positional_correction: 0.45,
        }
    }
}

impl SoftWheelSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !(8..=128).contains(&self.radial_segments) {
            return Err("soft wheel radial_segments must be in 8..=128".into());
        }
        if !(1..=9).contains(&self.width_rows) {
            return Err("soft wheel width_rows must be in 1..=9".into());
        }
        if !self.contact_skin.is_finite() || self.contact_skin < 0.0 {
            return Err("soft wheel contact_skin must be finite and non-negative".into());
        }
        if !self.max_deflection_ratio.is_finite()
            || !(0.0..=0.95).contains(&self.max_deflection_ratio)
        {
            return Err("soft wheel max_deflection_ratio must be in 0..=0.95".into());
        }
        if !self.recovery_rate.is_finite() || self.recovery_rate < 0.0 {
            return Err("soft wheel recovery_rate must be finite and non-negative".into());
        }
        if !self.contact_stiffness.is_finite() || self.contact_stiffness < 0.0 {
            return Err("soft wheel contact_stiffness must be finite and non-negative".into());
        }
        if !self.contact_damping_ratio.is_finite() || self.contact_damping_ratio < 0.0 {
            return Err("soft wheel contact_damping_ratio must be finite and non-negative".into());
        }
        if !self.contact_compliance.is_finite() || self.contact_compliance < 0.0 {
            return Err("soft wheel contact_compliance must be finite and non-negative".into());
        }
        if !self.positional_correction.is_finite()
            || !(0.0..=1.0).contains(&self.positional_correction)
        {
            return Err("soft wheel positional_correction must be in 0..=1".into());
        }
        Ok(())
    }
}

/// Fixed association between a deformable tire mesh and its driven rigid
/// carrier. The carrier's ordinary rigid contacts are disabled when attached;
/// the tire particles provide the contact surface instead.
#[derive(Clone, Debug)]
pub struct SoftWheelAttachment {
    pub body_id: BodyId,
    pub radius: f32,
    pub half_width: f32,
    pub rim_radius: f32,
    pub settings: SoftWheelSettings,
    last_position: Vec3,
    last_rotation: Quat,
}

impl DeformationSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !self.target_spacing.is_finite() || self.target_spacing <= 0.0 {
            return Err("target spacing must be finite and greater than zero".into());
        }
        if self.max_particles == 0 {
            return Err("max particles must be greater than zero".into());
        }
        if self.iterations == 0 {
            return Err("iterations must be greater than zero".into());
        }
        if self.substeps == 0 {
            return Err("substeps must be greater than zero".into());
        }
        if !self.stiffness.is_finite() || self.stiffness < 0.0 {
            return Err("stiffness must be finite and non-negative".into());
        }
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err("damping must be finite and non-negative".into());
        }
        Ok(())
    }
}

/// Normalized binding of one source vertex to at most four particles.
///
/// Unused entries have index `u32::MAX` and weight zero.  [`VertexBinding::active`]
/// iterates only the initialized entries.  Barycentric extrapolation can produce
/// signed weights; they still sum to one and are normalized by the solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexBinding {
    pub indices: [u32; 4],
    pub weights: [f32; 4],
    pub count: usize,
}

impl VertexBinding {
    pub fn active(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        let count = self.count.min(MAX_BINDING_PARTICLES);
        (0..count).map(|index| (self.indices[index] as usize, self.weights[index]))
    }

    pub fn particle_indices(&self) -> &[u32] {
        &self.indices[..self.count.min(MAX_BINDING_PARTICLES)]
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Stable identifier for a soft body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SoftBodyId(pub u64);

impl SoftBodyId {
    pub fn get(self) -> u64 {
        self.0
    }
}

/// Diagnostics from the most recent [`SoftBody::step`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoftBodyStats {
    /// Number of contact projections accumulated during the step.
    pub contacts: usize,
    /// Largest positional contact correction observed during the step.
    pub max_penetration: f32,
    /// Largest distance-constraint error observed at a substep boundary.
    pub max_constraint_error: f32,
    /// Total solver iterations performed.
    pub iterations: usize,
    /// Number of integration substeps performed.
    pub substeps: u32,
}

#[derive(Clone, Debug)]
struct Particle {
    /// World-space rest position.
    rest: Vec3,
    position: Vec3,
    velocity: Vec3,
    /// Fixed for the lifetime of the soft body.  Total mass is one unit.
    inv_mass: f32,
    surface: bool,
}

#[derive(Clone, Debug)]
struct DistanceConstraint {
    a: usize,
    b: usize,
    rest_length: f32,
    surface: bool,
    lambda: f32,
}

#[derive(Clone, Debug)]
struct TetraConstraint {
    indices: [usize; 4],
    rest_edges: [Vec3; 3],
    /// Rest lengths are immutable under prototype rotation/translation and
    /// are precomputed to avoid six square roots per tetrahedron per iteration.
    rest_lengths: [f32; 6],
}

#[derive(Clone, Debug)]
struct Cluster {
    indices: Vec<usize>,
    rest_center: Vec3,
    /// Last valid shape-matching rotation, retained through singular contact
    /// configurations instead of snapping to an arbitrary axis.
    rotation: Mat3,
    global: bool,
}

#[derive(Clone, Copy, Debug)]
struct Projection {
    point: Vec3,
    normal: Vec3,
    penetration: f32,
}

/// A renderer-independent deformable triangle mesh.
#[derive(Clone, Debug)]
pub struct SoftBody {
    pub id: SoftBodyId,
    pub name: String,
    pub variant: DeformationVariant,
    pub settings: DeformationSettings,
    /// Optional driven-wheel attachment. Ordinary soft-body stepping is
    /// skipped for these bodies; World runs their coupled solver instead.
    wheel: Option<SoftWheelAttachment>,
    /// Gravity multiplier for this deformable body. Zero is useful for
    /// comparison scenes while still allowing solver and contact response.
    pub gravity_scale: f32,
    /// Pinned soft bodies have zero inverse mass. They can still be changed
    /// by explicit authoring commands such as affine scale, but solvers and
    /// contacts never move their particles.
    pub is_static: bool,
    pub bindings: Vec<VertexBinding>,
    /// Full local-space render/source mesh. UV and material seams are retained.
    source_mesh: MeshData,
    /// Local-space physics mesh, automatically simplified for dense inputs.
    /// Every vertex in this mesh has a collision binding and is contacted.
    collision_mesh: MeshData,
    /// Fixed world-space offset which makes the binding reproduce the source
    /// vertex at rest.  It does not change during simulation.
    binding_offsets: Vec<Vec3>,
    collision_bindings: Vec<VertexBinding>,
    collision_binding_offsets: Vec<Vec3>,
    /// World transform of the rest meshes, used when rebuilding a collision LOD.
    rest_position: Vec3,
    rest_rotation: Quat,
    /// Cached affine map used to transport approximate binding offsets.
    binding_gradient: Mat3,
    /// Affine map associated with [`SoftBody::last_positions`].  External
    /// authoring changes update the current map immediately, so swept
    /// contacts must use this previous map for their start samples.
    last_binding_gradient: Mat3,
    particles: Vec<Particle>,
    /// Positions at the last completed step, used to sweep externally applied
    /// deformations back through colliders instead of tunnelling through them.
    last_positions: Vec<Vec3>,
    deformation_dirty: bool,
    /// True while a sequence of soft/soft pair corrections is being resolved.
    /// The saved start state is captured only on the first correction.
    soft_collision_started: bool,
    distance_constraints: Vec<DistanceConstraint>,
    tetrahedra: Vec<TetraConstraint>,
    clusters: Vec<Cluster>,
    effective_spacing: f32,
    total_mass: f32,
    contact_multipliers: Vec<f32>,
    contact_multiplier_normals: Vec<Vec3>,
    contact_normals: Vec<Vec3>,
    contact_surface_velocities: Vec<Vec3>,
    contact_frictions: Vec<f32>,
    contact_active: Vec<bool>,
    contact_counts: Vec<usize>,
    collision_vertex_limit: usize,
}

/// Build a deterministic physics LOD by remapping a physical-grid clustering.
/// Degenerate triangles and duplicate remapped triangles are removed. The render
/// mesh is deliberately not passed through this function: UV/normal seams and
/// material ranges remain intact for presentation.
fn decimate_collision_mesh(mesh: &MeshData, maximum: usize) -> MeshData {
    if maximum == 0 || mesh.vertices.len() <= maximum {
        return mesh.clone();
    }
    let Some((minimum, upper)) = mesh.bounds() else {
        return fallback_collision_lod(mesh, maximum);
    };
    let extent = upper - minimum;
    let largest = extent.max_element();
    if !largest.is_finite() || largest <= 0.0 {
        return fallback_collision_lod(mesh, maximum);
    }
    let mut axes = [
        extent.x.abs() as f64,
        extent.y.abs() as f64,
        extent.z.abs() as f64,
    ];
    axes.sort_by(|a, b| b.total_cmp(a));
    let [a, b, c] = axes;
    let target = maximum.max(1) as f64;
    let largest_f64 = largest as f64;
    let mut cell_size = if c > largest_f64 * 1.0e-6 {
        (a * b * c / target).cbrt()
    } else if b > largest_f64 * 1.0e-6 {
        (a * b / target).sqrt()
    } else {
        a / target
    };
    if !cell_size.is_finite() || cell_size <= 0.0 {
        cell_size = largest_f64 / target;
    }
    cell_size = cell_size.max(largest_f64 * 1.0e-6);
    // Start a little finer than the bounding-volume estimate. Surface meshes
    // occupy fewer cells than that estimate predicts; the retry loop grows
    // the cells again if the hard vertex budget requires it.
    cell_size *= 0.65;

    for _ in 0..MAX_COLLISION_LOD_ATTEMPTS {
        let mut cell_to_index: HashMap<(i32, i32, i32), usize> = HashMap::new();
        let mut remap = vec![0_u32; mesh.vertices.len()];
        let mut sums = Vec::<Vec3>::new();
        let mut counts = Vec::<usize>::new();
        let mut failed = false;
        for (vertex_index, &vertex) in mesh.vertices.iter().enumerate() {
            let mut cell = [0_i32; 3];
            for axis in 0..3 {
                let coordinate = ((vertex[axis] as f64 - minimum[axis] as f64) / cell_size).floor();
                if !coordinate.is_finite()
                    || coordinate < i32::MIN as f64
                    || coordinate >= i32::MAX as f64
                {
                    failed = true;
                    break;
                }
                cell[axis] = coordinate as i32;
            }
            if failed {
                break;
            }
            let key = (cell[0], cell[1], cell[2]);
            let index = if let Some(&index) = cell_to_index.get(&key) {
                index
            } else {
                if sums.len() >= u32::MAX as usize {
                    failed = true;
                    break;
                }
                let index = sums.len();
                cell_to_index.insert(key, index);
                sums.push(Vec3::ZERO);
                counts.push(0);
                index
            };
            remap[vertex_index] = index as u32;
            sums[index] += vertex;
            counts[index] += 1;
        }
        if failed {
            cell_size *= 1.5;
            continue;
        }
        let vertices = sums
            .into_iter()
            .zip(counts)
            .map(|(sum, count)| sum / count.max(1) as f32)
            .collect::<Vec<_>>();
        if vertices.iter().any(|vertex| !vertex.is_finite()) {
            cell_size *= 1.5;
            continue;
        }
        let mut triangles = Vec::new();
        let mut seen = HashSet::new();
        for triangle in &mesh.triangles {
            let remapped = [
                remap[triangle[0] as usize],
                remap[triangle[1] as usize],
                remap[triangle[2] as usize],
            ];
            if remapped[0] == remapped[1]
                || remapped[1] == remapped[2]
                || remapped[0] == remapped[2]
            {
                continue;
            }
            let mut key = remapped;
            key.sort_unstable();
            if seen.insert(key) {
                triangles.push(remapped);
            }
        }
        if !vertices.is_empty() && !triangles.is_empty() && vertices.len() <= maximum {
            return MeshData {
                vertices,
                triangles,
            };
        }
        cell_size *= 1.35;
    }
    fallback_collision_lod(mesh, maximum)
}

/// Last-resort deterministic LOD for pathological quantization cases. It
/// preserves a bounded, valid index buffer even when clustering cannot find a
/// useful surface approximation.
fn fallback_collision_lod(mesh: &MeshData, maximum: usize) -> MeshData {
    let count = maximum.min(mesh.vertices.len());
    if count == 0 {
        return MeshData {
            vertices: Vec::new(),
            triangles: Vec::new(),
        };
    }
    let selected = if count == 1 {
        vec![0_u32]
    } else {
        (0..count)
            .map(|index| {
                (index as u128 * (mesh.vertices.len() - 1) as u128 / (count - 1) as u128) as u32
            })
            .collect::<Vec<_>>()
    };
    let mut remap = vec![u32::MAX; mesh.vertices.len()];
    for (new_index, old_index) in selected.iter().copied().enumerate() {
        remap[old_index as usize] = new_index as u32;
    }
    let mut triangles = Vec::new();
    let mut seen = HashSet::new();
    for triangle in &mesh.triangles {
        let remapped = [
            remap[triangle[0] as usize],
            remap[triangle[1] as usize],
            remap[triangle[2] as usize],
        ];
        if remapped.contains(&u32::MAX)
            || remapped[0] == remapped[1]
            || remapped[1] == remapped[2]
            || remapped[0] == remapped[2]
        {
            continue;
        }
        let mut key = remapped;
        key.sort_unstable();
        if seen.insert(key) {
            triangles.push(remapped);
        }
    }
    MeshData {
        vertices: selected
            .into_iter()
            .map(|index| mesh.vertices[index as usize])
            .collect(),
        triangles,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vertex_bindings(
    mesh: &MeshData,
    local_particle_positions: &[Vec3],
    spacing: f32,
    particle_grid: &ParticleGrid,
    rest_particle_positions: &[Vec3],
    position: Vec3,
    rotation: Quat,
    nearest_storage: &mut Vec<(f32, usize)>,
) -> (Vec<VertexBinding>, Vec<Vec3>) {
    let mut bindings = Vec::with_capacity(mesh.vertices.len());
    let mut offsets = Vec::with_capacity(mesh.vertices.len());
    for &vertex in &mesh.vertices {
        let binding = bind_vertex(
            vertex,
            local_particle_positions,
            spacing,
            particle_grid,
            nearest_storage,
        );
        let weighted_rest = bound_position_from_positions_with_gradient(
            rest_particle_positions,
            binding,
            Vec3::ZERO,
            Mat3::IDENTITY,
        );
        let rest_source = position + rotation * vertex;
        let offset = rest_source - weighted_rest;
        bindings.push(binding);
        offsets.push(if offset.length_squared() <= 1.0e-12 {
            Vec3::ZERO
        } else {
            offset
        });
    }
    (bindings, offsets)
}

impl SoftBody {
    /// Build a soft body from a local-space triangle mesh.
    ///
    /// `position` and `rotation` place the initial rest mesh in world space.
    /// The input triangle count does not determine particle mass or density.
    pub fn from_mesh(
        name: impl Into<String>,
        mesh: MeshData,
        position: Vec3,
        rotation: Quat,
        settings: DeformationSettings,
    ) -> Result<SoftBody, String> {
        mesh.validate()?;
        if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
            return Err("a soft body needs vertices and triangles".into());
        }
        if !position.is_finite() {
            return Err("soft body transform must be finite".into());
        }
        let Some(rotation) = normalized_rotation(rotation) else {
            return Err("soft body rotation must be finite and non-zero".into());
        };
        settings.validate()?;
        // The BVH is immutable for the lifetime of construction.  In
        // particular, do not rebuild it for each lattice or ray query.
        let triangle_bvh = TriangleBvh::new(&mesh);
        let (generated, effective_spacing) = generate_layout(&mesh, &settings, &triangle_bvh)?;
        if generated.is_empty() || generated.len() > u32::MAX as usize {
            return Err("could not generate a usable particle layout".into());
        }

        let local_positions: Vec<Vec3> = generated.iter().map(|p| p.position).collect();
        let particle_grid = ParticleGrid::new(&local_positions, effective_spacing);
        let particles: Vec<Particle> = generated
            .iter()
            .map(|generated_particle| Particle {
                rest: position + rotation * generated_particle.position,
                position: position + rotation * generated_particle.position,
                velocity: Vec3::ZERO,
                // Keeping total mass fixed avoids deriving density from the
                // source polygon count.  All particles have equal mass.
                inv_mass: generated.len() as f32,
                surface: generated_particle.surface,
            })
            .collect();
        if particles
            .iter()
            .any(|particle| !particle.rest.is_finite() || !particle.position.is_finite())
        {
            return Err("soft body transform produces non-finite particles".into());
        }
        let rest_particle_positions = particles
            .iter()
            .map(|particle| particle.position)
            .collect::<Vec<_>>();
        let mut nearest_storage = Vec::with_capacity(8);
        let (bindings, binding_offsets) = build_vertex_bindings(
            &mesh,
            &local_positions,
            effective_spacing,
            &particle_grid,
            &rest_particle_positions,
            position,
            rotation,
            &mut nearest_storage,
        );
        let collision_mesh = decimate_collision_mesh(&mesh, settings.collision_vertex_limit);
        collision_mesh.validate()?;
        let (collision_bindings, collision_binding_offsets) = if collision_mesh == mesh {
            (bindings.clone(), binding_offsets.clone())
        } else {
            build_vertex_bindings(
                &collision_mesh,
                &local_positions,
                effective_spacing,
                &particle_grid,
                &rest_particle_positions,
                position,
                rotation,
                &mut nearest_storage,
            )
        };

        let (distance_constraints, tetrahedra, clusters) =
            build_constraints(&particles, effective_spacing);
        let count = particles.len();
        let collision_vertex_limit = settings.collision_vertex_limit;
        let id = SoftBodyId(NEXT_SOFT_BODY_ID.fetch_add(1, Ordering::Relaxed));
        Ok(Self {
            id,
            name: name.into(),
            variant: DeformationVariant::VbdMesh,
            settings,
            wheel: None,
            gravity_scale: 1.0,
            is_static: false,
            bindings,
            source_mesh: mesh,
            collision_mesh,
            binding_offsets,
            collision_bindings,
            collision_binding_offsets,
            rest_position: position,
            rest_rotation: rotation,
            binding_gradient: Mat3::IDENTITY,
            last_binding_gradient: Mat3::IDENTITY,
            last_positions: particles.iter().map(|particle| particle.position).collect(),
            deformation_dirty: false,
            soft_collision_started: false,
            particles,
            distance_constraints,
            tetrahedra,
            clusters,
            effective_spacing,
            total_mass: 1.0,
            contact_multipliers: vec![0.0; count],
            contact_multiplier_normals: vec![Vec3::ZERO; count],
            contact_normals: vec![Vec3::ZERO; count],
            contact_surface_velocities: vec![Vec3::ZERO; count],
            contact_frictions: vec![0.0; count],
            contact_active: vec![false; count],
            contact_counts: vec![0; count],
            collision_vertex_limit,
        })
    }

    /// Clone a rest-pose prototype into a new world transform. This is used
    /// by the model library to reuse expensive automatic tessellation and
    /// vertex bindings across instances without sharing mutable simulation
    /// state.
    pub fn clone_with_transform(
        &self,
        name: impl Into<String>,
        position: Vec3,
        rotation: Quat,
    ) -> Self {
        // This method cannot return a Result without breaking its prototype
        // API. Invalid input therefore falls back to a safe identity transform;
        // scenario spawning validates and rejects the same inputs explicitly.
        let position = if position.is_finite() {
            position
        } else {
            Vec3::ZERO
        };
        let rotation = normalized_rotation(rotation).unwrap_or(Quat::IDENTITY);
        let old_position = if self.rest_position.is_finite() {
            self.rest_position
        } else {
            Vec3::ZERO
        };
        let old_rotation = normalized_rotation(self.rest_rotation).unwrap_or(Quat::IDENTITY);
        // Compose T_new * T_old^-1. Prototypes are normally cached at the
        // origin, but the public API also accepts prototypes authored elsewhere.
        let relative_rotation = rotation * old_rotation.conjugate();
        let relative_matrix = Mat3::from_quat(relative_rotation);
        let translation = position - relative_matrix * old_position;
        let transform_point = |point: Vec3| translation + relative_matrix * point;
        let mut result = self.clone();
        result.name = name.into();
        result.id = SoftBodyId(0);
        result.rest_position = position;
        result.rest_rotation = rotation;
        for particle in &mut result.particles {
            particle.rest = transform_point(particle.rest);
            particle.position = transform_point(particle.position);
            particle.velocity = relative_matrix * particle.velocity;
        }
        for offset in &mut result.binding_offsets {
            *offset = relative_matrix * *offset;
        }
        for offset in &mut result.collision_binding_offsets {
            *offset = relative_matrix * *offset;
        }
        for tetrahedron in &mut result.tetrahedra {
            for edge in &mut tetrahedron.rest_edges {
                *edge = relative_matrix * *edge;
            }
        }
        for cluster in &mut result.clusters {
            cluster.rest_center = transform_point(cluster.rest_center);
            cluster.rotation = relative_matrix * cluster.rotation * relative_matrix.transpose();
        }
        for last in &mut result.last_positions {
            *last = transform_point(*last);
        }
        result.binding_gradient =
            relative_matrix * self.binding_gradient * relative_matrix.transpose();
        result.last_binding_gradient =
            relative_matrix * self.last_binding_gradient * relative_matrix.transpose();
        result.deformation_dirty = false;
        if let Some(wheel) = &mut result.wheel {
            wheel.last_position = position;
            wheel.last_rotation = rotation;
        }
        result.reset();
        result
    }

    /// Builder-style variant selection, useful when constructing content.
    pub fn with_variant(mut self, variant: DeformationVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn set_variant(&mut self, variant: DeformationVariant) {
        self.variant = variant;
    }

    pub fn source_mesh(&self) -> &MeshData {
        &self.source_mesh
    }

    /// Rest mesh used for physics contacts. Dense inputs may be automatically
    /// simplified; the full render/source mesh remains available separately.
    pub fn collision_rest_mesh(&self) -> &MeshData {
        &self.collision_mesh
    }

    pub fn bindings(&self) -> &[VertexBinding] {
        &self.bindings
    }

    /// Largest rest correction used by the approximate vertex binding fallback.
    /// This is useful when validating automatic bindings on dense assets.
    pub fn max_binding_offset(&self) -> f32 {
        self.binding_offsets
            .iter()
            .map(|offset| offset.length())
            .fold(0.0_f32, f32::max)
    }

    pub fn binding_offset(&self, vertex: usize) -> Option<Vec3> {
        self.binding_offsets.get(vertex).copied()
    }

    /// Rebuild the physics collision LOD with a vertex budget. Every vertex
    /// in the resulting collision mesh is visited by binding contacts.
    /// Particle contacts are independent of this budget. A limit of zero
    /// disables only binding contacts and retains the current mesh for export.
    pub fn set_collision_vertex_limit(&mut self, limit: usize) {
        self.collision_vertex_limit = limit;
        self.settings.collision_vertex_limit = limit;
        if limit == 0 {
            return;
        }
        let collision_mesh = decimate_collision_mesh(&self.source_mesh, limit);
        let rotation = if self.rest_rotation.length_squared() > EPSILON {
            self.rest_rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let inverse_rotation = rotation.conjugate();
        let local_rest = self
            .particles
            .iter()
            .map(|particle| inverse_rotation * (particle.rest - self.rest_position))
            .collect::<Vec<_>>();
        let rest_positions = self
            .particles
            .iter()
            .map(|particle| particle.rest)
            .collect::<Vec<_>>();
        let grid = ParticleGrid::new(&local_rest, self.effective_spacing);
        let mut nearest_storage = Vec::with_capacity(8);
        let (bindings, offsets) = build_vertex_bindings(
            &collision_mesh,
            &local_rest,
            self.effective_spacing,
            &grid,
            &rest_positions,
            self.rest_position,
            rotation,
            &mut nearest_storage,
        );
        self.collision_mesh = collision_mesh;
        self.collision_bindings = bindings;
        self.collision_binding_offsets = offsets;
    }

    /// Current binding-contact vertex limit, including zero for particles only.
    pub fn collision_vertex_limit(&self) -> usize {
        self.collision_vertex_limit
    }

    /// Allocate the current world-space particle positions.
    pub fn particle_positions(&self) -> Vec<Vec3> {
        self.particles
            .iter()
            .map(|particle| particle.position)
            .collect()
    }

    /// Allocate the current world-space particle positions.
    pub fn particle_positions_vec(&self) -> Vec<Vec3> {
        self.particle_positions()
    }

    /// Current particle velocities, primarily for diagnostics and tests.
    pub fn particle_velocities(&self) -> Vec<Vec3> {
        self.particles
            .iter()
            .map(|particle| particle.velocity)
            .collect()
    }

    /// Allocate the world-space rest particle positions.
    pub fn rest_particle_positions(&self) -> Vec<Vec3> {
        self.particles
            .iter()
            .map(|particle| particle.rest)
            .collect()
    }

    pub fn total_mass(&self) -> f32 {
        self.total_mass
    }

    /// Set the total mass without changing the generated particle layout.
    /// Pinned bodies retain their configured mass for a later transition back
    /// to dynamic, but all particle inverse masses remain zero.
    pub fn set_mass(&mut self, mass: f32) -> Result<(), String> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err("soft-body mass must be finite and greater than zero".into());
        }
        let dynamic_inverse = self.particles.len() as f32 / mass;
        if !dynamic_inverse.is_finite() || dynamic_inverse <= 0.0 {
            return Err("soft-body mass produces an invalid inverse mass".into());
        }
        self.total_mass = mass;
        let inverse = if self.is_static { 0.0 } else { dynamic_inverse };
        for particle in &mut self.particles {
            particle.inv_mass = inverse;
        }
        Ok(())
    }

    /// Pin or unpin every particle. Explicit deformation commands remain
    /// available on pinned bodies for deterministic comparison scenes.
    pub fn set_static(&mut self, is_static: bool) {
        self.is_static = is_static;
        let inverse = if is_static {
            0.0
        } else {
            self.particles.len() as f32 / self.total_mass
        };
        for particle in &mut self.particles {
            particle.inv_mass = inverse;
            if is_static {
                particle.velocity = Vec3::ZERO;
            }
        }
    }

    pub fn set_linear_velocity(&mut self, velocity: Vec3) -> Result<(), String> {
        if !velocity.is_finite() {
            return Err("soft-body linear velocity must be finite".into());
        }
        for particle in &mut self.particles {
            particle.velocity = if self.is_static { Vec3::ZERO } else { velocity };
        }
        Ok(())
    }

    pub fn set_gravity_scale(&mut self, scale: f32) -> Result<(), String> {
        if !scale.is_finite() {
            return Err("soft-body gravity scale must be finite".into());
        }
        self.gravity_scale = scale;
        Ok(())
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Number of generated distance, tetrahedral, and shape-matching constraints.
    /// Useful when comparing solver cost across assets and variants.
    pub fn constraint_counts(&self) -> (usize, usize, usize) {
        (
            self.distance_constraints.len(),
            self.tetrahedra.len(),
            self.clusters.len(),
        )
    }

    /// Advance the deformation by `dt` seconds.
    ///
    /// Invalid time or gravity inputs are ignored rather than allowing NaNs to
    /// enter the simulation.  The returned statistics describe work performed
    /// during this call.
    pub fn step(&mut self, dt: f32, gravity: Vec3, rigid_bodies: &[&Body]) -> SoftBodyStats {
        let mut stats = SoftBodyStats::default();
        self.soft_collision_started = false;
        if self.is_static
            || !dt.is_finite()
            || dt <= 0.0
            || !gravity.is_finite()
            || self.particles.is_empty()
        {
            return stats;
        }
        let substeps = self.settings.substeps.clamp(1, MAX_SUBSTEPS);
        let iterations = self.settings.iterations.clamp(1, MAX_ITERATIONS);
        let h = dt / substeps as f32;
        if !h.is_finite() || h <= 0.0 {
            return stats;
        }

        let mut external_collision_start =
            self.deformation_dirty.then(|| self.last_positions.clone());
        let mut external_collision_gradient =
            self.deformation_dirty.then_some(self.last_binding_gradient);
        for _ in 0..substeps {
            stats.substeps += 1;
            self.clear_contacts();
            let integration_start: Vec<Vec3> = self
                .particles
                .iter()
                .map(|particle| particle.position)
                .collect();
            let collision_start = external_collision_start
                .take()
                .unwrap_or_else(|| integration_start.clone());
            let collision_start_gradient = external_collision_gradient
                .take()
                .unwrap_or(self.binding_gradient);

            let damping_rate = if self.settings.damping.is_finite() && self.settings.damping >= 0.0
            {
                self.settings.damping
            } else {
                0.0
            };
            let damping = (-damping_rate * h).exp().clamp(0.0, 1.0);
            for (index, particle) in self.particles.iter_mut().enumerate() {
                if !particle.position.is_finite() {
                    particle.position = integration_start[index];
                }
                particle.velocity =
                    (particle.velocity + gravity * self.gravity_scale * h) * damping;
                if !particle.velocity.is_finite() {
                    particle.velocity = Vec3::ZERO;
                }
                particle.position += particle.velocity * h;
                if !particle.position.is_finite() {
                    particle.position = integration_start[index];
                    particle.velocity = Vec3::ZERO;
                }
            }

            if self.variant == DeformationVariant::ParticleXpbd {
                for constraint in &mut self.distance_constraints {
                    constraint.lambda = 0.0;
                }
            }

            // Velocity was integrated from forces above. Positional constraint
            // and contact corrections update the meshes but deliberately do
            // not feed back into velocity: doing so can pump energy when an
            // authored deformation recovers against a floor and launches the
            // body. Contact response below still removes relative normal
            // velocity instead of reflecting it.

            // The first pass uses the pre-external-deformation positions for
            // a continuous hit. Later passes use the latest positions, so a
            // deep penetration cannot be reinterpreted as an exit through the
            // opposite face of a floor.
            let mut collision_origin = collision_start.clone();
            for _ in 0..iterations {
                match self.variant {
                    DeformationVariant::VbdMesh => self.solve_vbd(),
                    DeformationVariant::ParticleXpbd => self.solve_particle_xpbd(),
                    DeformationVariant::ShapeMatching => self.solve_shape_matching(),
                }
                stats.iterations += 1;
                if self.settings.collision_enabled {
                    self.resolve_particle_collisions(&collision_origin, rigid_bodies, &mut stats);
                    collision_origin = self
                        .particles
                        .iter()
                        .map(|particle| particle.position)
                        .collect();
                }
            }

            if self.settings.collision_enabled {
                // The first final pass sweeps from the pre-integration (or
                // pre-authoring) samples. Later passes use the corrected
                // current state, preventing deep penetrations from being
                // interpreted as exits through the opposite face.
                self.resolve_all_collisions(
                    &collision_start,
                    collision_start_gradient,
                    rigid_bodies,
                    &mut stats,
                );
            }

            // Contact response removes relative normal velocity instead of
            // reflecting it, avoiding artificial restitution/bounce.
            if self.settings.collision_enabled {
                self.apply_contact_velocity_response();
            }
            self.sanitize_particles(&integration_start);
            self.last_positions = self
                .particles
                .iter()
                .map(|particle| particle.position)
                .collect();
            self.deformation_dirty = false;
            self.update_binding_gradient();
            self.last_binding_gradient = self.binding_gradient;
            stats.max_constraint_error = stats.max_constraint_error.max(self.constraint_error());
        }
        stats
    }

    /// Apply a vector displacement with a smooth radial falloff.
    ///
    /// The falloff is one at `center` and zero at `radius`; `strength` scales
    /// the vector.  Invalid arguments are ignored.
    pub fn apply_radial_displacement(
        &mut self,
        center: Vec3,
        radius: f32,
        displacement: Vec3,
        strength: f32,
    ) {
        if !center.is_finite()
            || !displacement.is_finite()
            || !strength.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
        {
            return;
        }
        let mut changed = false;
        for particle in &mut self.particles {
            if !particle.position.is_finite() {
                particle.position = particle.rest;
            }
            let distance = (particle.position - center).length();
            if distance >= radius {
                continue;
            }
            let falloff = 1.0 - distance / radius;
            let delta = displacement * (strength * falloff * falloff);
            if delta.is_finite() {
                particle.position += delta;
                changed = true;
            }
        }
        if changed {
            self.deformation_dirty = true;
            self.update_binding_gradient();
        }
    }

    /// Apply a deterministic component-wise scale about a world-space center.
    /// This is a test/content authoring primitive for exercising extreme
    /// deformation; normal gameplay should use forces or contacts instead.
    pub fn apply_affine_scale(&mut self, center: Vec3, scale: Vec3) {
        if !center.is_finite()
            || !scale.is_finite()
            || scale.x.abs() > 1.0e4
            || scale.y.abs() > 1.0e4
            || scale.z.abs() > 1.0e4
        {
            return;
        }
        let mut changed = false;
        for particle in &mut self.particles {
            let delta = Vec3::new(
                (scale.x - 1.0) * (particle.position.x - center.x),
                (scale.y - 1.0) * (particle.position.y - center.y),
                (scale.z - 1.0) * (particle.position.z - center.z),
            );
            if delta.is_finite() && delta != Vec3::ZERO {
                particle.position += delta;
                changed = true;
            }
        }
        if changed {
            self.deformation_dirty = true;
            self.update_binding_gradient();
        }
    }

    /// Current particle bounds without allocating the render-vertex array.
    pub fn particle_aabb(&self) -> (Vec3, Vec3) {
        let mut minimum = Vec3::splat(f32::INFINITY);
        let mut maximum = Vec3::splat(f32::NEG_INFINITY);
        for particle in &self.particles {
            minimum = minimum.min(particle.position);
            maximum = maximum.max(particle.position);
        }
        (minimum, maximum)
    }

    /// Start a soft/soft pair phase. The first correction in the phase keeps
    /// this baseline for every subsequent pair and for rigid cleanup.
    pub(crate) fn begin_soft_collision(&mut self) {
        if !self.deformation_dirty {
            self.last_positions = self.particle_positions();
            self.last_binding_gradient = self.binding_gradient;
        }
        self.soft_collision_started = true;
    }

    pub(crate) fn end_soft_collision(&mut self) {
        self.soft_collision_started = false;
    }

    /// Resolve contacts between two deformable bodies using their current
    /// particle surfaces. This is a position-based approximation; self
    /// collision within one body remains a separate future work item.
    pub fn resolve_soft_collision(&mut self, other: &mut Self) -> usize {
        if self.is_static && other.is_static {
            return 0;
        }
        let radius = (self.effective_spacing + other.effective_spacing) * 0.5;
        if !radius.is_finite() || radius <= EPSILON {
            return 0;
        }
        let (self_min, self_max) = self.particle_aabb();
        let (other_min, other_max) = other.particle_aabb();
        // Particle contact has a finite skin radius. Expand both bounds before
        // rejection so nearby particles in a small AABB gap are not missed.
        let expansion = Vec3::splat(radius);
        let (self_min, self_max) = (self_min - expansion, self_max + expansion);
        let (other_min, other_max) = (other_min - expansion, other_max + expansion);
        if self_max.x < other_min.x
            || other_max.x < self_min.x
            || self_max.y < other_min.y
            || other_max.y < self_min.y
            || self_max.z < other_min.z
            || other_max.z < self_min.z
        {
            return 0;
        }
        let self_start = self.particle_positions();
        let other_start = other.particle_positions();
        let self_start_gradient = self.binding_gradient;
        let other_start_gradient = other.binding_gradient;
        let other_positions = other_start.clone();
        let grid = ParticleGrid::new(&other_positions, radius);
        let mut contacts = 0;
        for index in 0..self.particles.len() {
            let neighbors = grid.neighbors_within(self.particles[index].position, radius);
            for other_index in neighbors {
                let delta = self.particles[index].position - other.particles[other_index].position;
                let distance = delta.length();
                if distance >= radius {
                    continue;
                }
                let normal = if distance > EPSILON {
                    delta / distance
                } else {
                    let rest_delta = self.particles[index].rest - other.particles[other_index].rest;
                    if rest_delta.length_squared() > EPSILON {
                        rest_delta.normalize()
                    } else {
                        Vec3::X
                    }
                };
                let inverse_a = self.particles[index].inv_mass;
                let inverse_b = other.particles[other_index].inv_mass;
                let inverse_sum = inverse_a + inverse_b;
                if inverse_sum <= EPSILON || !inverse_sum.is_finite() {
                    continue;
                }
                let correction = normal * ((radius - distance) / inverse_sum);
                self.particles[index].position += correction * inverse_a;
                other.particles[other_index].position -= correction * inverse_b;
                if self.particles[index].position.is_finite()
                    && other.particles[other_index].position.is_finite()
                {
                    contacts += 1;
                }
            }
        }
        if contacts > 0 {
            // Keep the earliest pre-correction state for the rigid cleanup
            // sweep. Later pairs in the same phase must not overwrite it.
            if !self.soft_collision_started {
                self.last_positions = self_start;
                self.last_binding_gradient = self_start_gradient;
                self.soft_collision_started = true;
            }
            if !other.soft_collision_started {
                other.last_positions = other_start;
                other.last_binding_gradient = other_start_gradient;
                other.soft_collision_started = true;
            }
            self.deformation_dirty = true;
            other.deformation_dirty = true;
            self.update_binding_gradient();
            other.update_binding_gradient();
        }
        contacts
    }

    /// Re-project current particles and collision vertices after a soft/soft
    /// correction, before the next fixed step.
    pub fn resolve_rigid_contacts(&mut self, rigid_bodies: &[&Body]) -> SoftBodyStats {
        let mut stats = SoftBodyStats::default();
        if self.is_static || rigid_bodies.is_empty() || !self.settings.collision_enabled {
            self.soft_collision_started = false;
            return stats;
        }
        self.clear_contacts();
        let (start, start_gradient) = if self.deformation_dirty {
            (self.last_positions.clone(), self.last_binding_gradient)
        } else {
            (self.particle_positions(), self.binding_gradient)
        };
        self.resolve_all_collisions(&start, start_gradient, rigid_bodies, &mut stats);
        self.apply_contact_velocity_response();
        self.last_positions = self.particle_positions();
        self.deformation_dirty = false;
        self.update_binding_gradient();
        self.last_binding_gradient = self.binding_gradient;
        self.soft_collision_started = false;
        stats
    }

    /// Restore the initial world-space particle layout and zero velocities.
    pub fn reset(&mut self) {
        for particle in &mut self.particles {
            particle.position = particle.rest;
            particle.velocity = Vec3::ZERO;
        }
        self.last_positions = self
            .particles
            .iter()
            .map(|particle| particle.position)
            .collect();
        self.deformation_dirty = false;
        self.soft_collision_started = false;
        self.binding_gradient = Mat3::IDENTITY;
        self.last_binding_gradient = Mat3::IDENTITY;
        for cluster in &mut self.clusters {
            cluster.rotation = Mat3::IDENTITY;
        }
        self.clear_contacts();
    }

    /// World-space source vertices obtained from the current particle bindings.
    pub fn render_positions(&self) -> Vec<Vec3> {
        let gradient = self.binding_gradient;
        self.bindings
            .iter()
            .zip(&self.binding_offsets)
            .map(|(&binding, &offset)| {
                bound_position_with_gradient(&self.particles, binding, offset, gradient)
            })
            .collect()
    }

    /// Regenerate the actual physics collision mesh from its deformed
    /// bindings. This is the mesh whose vertices are visited by contacts.
    pub fn current_collision_mesh(&self) -> MeshData {
        let gradient = self.binding_gradient;
        MeshData {
            vertices: self
                .collision_bindings
                .iter()
                .zip(&self.collision_binding_offsets)
                .map(|(&binding, &offset)| {
                    bound_position_with_gradient(&self.particles, binding, offset, gradient)
                })
                .collect(),
            triangles: self.collision_mesh.triangles.clone(),
        }
    }

    /// Full deformed render mesh, including UV/material seam vertices.
    pub fn current_render_mesh(&self) -> MeshData {
        MeshData {
            vertices: self.render_positions(),
            triangles: self.source_mesh.triangles.clone(),
        }
    }

    /// Conservative world-space AABB of the full current render vertices.
    /// Use [`SoftBody::current_collision_mesh`] for the actual physics LOD.
    pub fn current_aabb(&self) -> (Vec3, Vec3) {
        // Avoid allocating a second full render-vertex array just to compute
        // bounds.  Keep the old all-or-particle fallback for invalid output.
        let mut minimum = Vec3::splat(f32::INFINITY);
        let mut maximum = Vec3::splat(f32::NEG_INFINITY);
        let gradient = self.binding_gradient;
        let mut valid = !self.bindings.is_empty();
        for (&binding, &offset) in self.bindings.iter().zip(&self.binding_offsets) {
            let point = bound_position_with_gradient(&self.particles, binding, offset, gradient);
            if !point.is_finite() {
                valid = false;
                break;
            }
            minimum = minimum.min(point);
            maximum = maximum.max(point);
        }
        if valid {
            return (minimum, maximum);
        }
        minimum = Vec3::splat(f32::INFINITY);
        maximum = Vec3::splat(f32::NEG_INFINITY);
        for particle in &self.particles {
            minimum = minimum.min(particle.position);
            maximum = maximum.max(particle.position);
        }
        (minimum, maximum)
    }

    /// Maximum particle displacement from the initial rest layout.
    pub fn max_displacement(&self) -> f32 {
        self.particles
            .iter()
            .map(|particle| (particle.position - particle.rest).length())
            .fold(0.0_f32, |maximum, displacement| {
                if displacement.is_finite() {
                    maximum.max(displacement)
                } else {
                    f32::MAX
                }
            })
    }

    fn update_binding_gradient(&mut self) {
        let rest = self
            .particles
            .iter()
            .map(|particle| particle.rest)
            .collect::<Vec<_>>();
        let current = self
            .particles
            .iter()
            .map(|particle| particle.position)
            .collect::<Vec<_>>();
        let tolerance = (self.effective_spacing * 1.0e-6).max(1.0e-7);
        let unchanged = rest.iter().zip(&current).all(|(rest, current)| {
            rest.is_finite()
                && current.is_finite()
                && (rest - current).length_squared() <= tolerance * tolerance
        });
        self.binding_gradient = if unchanged || rest.len() != current.len() {
            // A rank-deficient pseudo-inverse is a projection, not the
            // identity. In particular, do not distort a motionless planar or
            // severely capped layout merely because it has no volume.
            Mat3::IDENTITY
        } else {
            deformation_gradient(&rest, &current, self.effective_spacing)
        };
    }

    fn normalized_stiffness(&self) -> f32 {
        if self.settings.stiffness.is_finite() {
            self.settings.stiffness.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn clear_contacts(&mut self) {
        self.contact_multipliers.fill(0.0);
        self.contact_multiplier_normals.fill(Vec3::ZERO);
        self.contact_normals.fill(Vec3::ZERO);
        self.contact_surface_velocities.fill(Vec3::ZERO);
        self.contact_frictions.fill(0.0);
        self.contact_active.fill(false);
        self.contact_counts.fill(0);
    }

    fn sanitize_particles(&mut self, fallback: &[Vec3]) {
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if !particle.position.is_finite() {
                particle.position = fallback.get(index).copied().unwrap_or(particle.rest);
            }
            if !particle.velocity.is_finite() {
                particle.velocity = Vec3::ZERO;
            }
        }
    }

    fn constraint_error(&self) -> f32 {
        self.distance_constraints
            .iter()
            .map(|constraint| {
                let a = self.particles[constraint.a].position;
                let b = self.particles[constraint.b].position;
                (a - b).length() - constraint.rest_length
            })
            .fold(0.0_f32, |maximum, error| {
                maximum.max(if error.is_finite() {
                    error.abs()
                } else {
                    f32::MAX
                })
            })
    }

    fn solve_vbd(&mut self) {
        let stiffness = self.normalized_stiffness();
        if stiffness <= 0.0 {
            return;
        }
        let spacing = self.effective_spacing;
        {
            let particles = &mut self.particles;
            for tetrahedron in &self.tetrahedra {
                solve_tetrahedron(particles, tetrahedron, stiffness, spacing);
            }
        }
        // Tetrahedra provide the main VBD path.  A small edge pass also covers
        // surface-only blocks and exactly flat assets, for which no nondegenerate
        // rest tetrahedron can be formed.
        let edge_stiffness = if self.tetrahedra.is_empty() {
            // Flat/open assets have no tetrahedral blocks.  Use a softer local
            // edge pass rather than silently turning VBD into the XPBD path.
            stiffness * 0.35
        } else {
            stiffness * 0.15
        };
        let particles = &mut self.particles;
        for constraint in &mut self.distance_constraints {
            solve_distance_constraint(particles, constraint, edge_stiffness, false);
        }
    }

    fn solve_particle_xpbd(&mut self) {
        let stiffness = self.normalized_stiffness();
        if stiffness <= 0.0 {
            return;
        }
        let particles = &mut self.particles;
        for constraint in &mut self.distance_constraints {
            // Surface constraints are ordered first and receive full
            // stiffness; interior constraints provide a softer structural
            // connection to the surface shell.
            let surface_scale = if constraint.surface { 1.0 } else { 0.5 };
            solve_distance_constraint(particles, constraint, stiffness * surface_scale, true);
        }
    }

    fn solve_shape_matching(&mut self) {
        let stiffness = self.normalized_stiffness();
        if stiffness <= 0.0 {
            return;
        }
        let spacing = self.effective_spacing;
        let iteration_start = self
            .particles
            .iter()
            .map(|particle| particle.position)
            .collect::<Vec<_>>();
        let particles = &mut self.particles;
        for cluster in &mut self.clusters {
            solve_cluster(particles, cluster, stiffness, spacing);
            // Overlapping local clusters must not accumulate into an
            // unbounded velocity. Bound the total correction from the start
            // of this solver iteration, not just each individual cluster.
            let maximum = spacing * 0.5;
            for (particle, start) in particles.iter_mut().zip(&iteration_start) {
                let delta = particle.position - *start;
                if delta.length_squared() > maximum * maximum {
                    particle.position = *start
                        + if delta.length_squared() > EPSILON {
                            delta.normalize() * maximum
                        } else {
                            Vec3::ZERO
                        };
                }
            }
        }
    }

    fn resolve_all_collisions(
        &mut self,
        start_positions: &[Vec3],
        start_gradient: Mat3,
        rigid_bodies: &[&Body],
        stats: &mut SoftBodyStats,
    ) {
        if rigid_bodies.is_empty() || self.is_static {
            return;
        }
        // Solver integration and elastic iterations may have moved particles
        // since the last gradient refresh. Refresh before evaluating any bound
        // vertex; the supplied start gradient remains attached to the swept
        // start samples below.
        self.update_binding_gradient();
        // Particle and bound-vertex passes alternate so a vertex correction is
        // propagated back to its particles and then rechecked.  The first
        // pass sweeps from the supplied start state; later passes use the
        // corrected current state. Three passes are enough for the usual
        // floor/contact cases without making the common path unbounded.
        for pass in 0..3 {
            let pass_positions = if pass == 0 {
                start_positions.to_vec()
            } else {
                self.particle_positions()
            };
            let pass_gradient = if pass == 0 {
                start_gradient
            } else {
                self.binding_gradient
            };
            let contacts_before = stats.contacts;
            self.resolve_particle_collisions(&pass_positions, rigid_bodies, stats);
            if stats.contacts > contacts_before {
                // Particle corrections changed the affine map used by bound
                // vertices. Refresh it before evaluating their current points,
                // while retaining `pass_gradient` for the swept start sample.
                self.update_binding_gradient();
            }
            let contacts_before = stats.contacts;
            self.resolve_binding_collisions(&pass_positions, pass_gradient, rigid_bodies, stats);
            if stats.contacts > contacts_before {
                // Vertex corrections also move particles; keep the exported
                // collision mesh and the next pass on the same affine state.
                self.update_binding_gradient();
            }
        }
    }

    fn resolve_particle_collisions(
        &mut self,
        start_positions: &[Vec3],
        rigid_bodies: &[&Body],
        stats: &mut SoftBodyStats,
    ) {
        if self.is_static || rigid_bodies.is_empty() {
            return;
        }
        let margin = (self.effective_spacing * 1.0e-4).max(1.0e-5);
        for index in 0..self.particles.len() {
            let start = start_positions
                .get(index)
                .copied()
                .unwrap_or(self.particles[index].rest);
            for body in rigid_bodies {
                let current = self.particles[index].position;
                let Some(projection) = projection_for_motion(start, current, body, margin) else {
                    continue;
                };
                let delta = projection.point - current;
                if !delta.is_finite() {
                    continue;
                }
                self.apply_particle_delta(
                    index,
                    delta,
                    projection.normal,
                    projection.penetration,
                    body,
                    stats,
                );
            }
        }
    }

    fn resolve_binding_collisions(
        &mut self,
        start_positions: &[Vec3],
        start_gradient: Mat3,
        rigid_bodies: &[&Body],
        stats: &mut SoftBodyStats,
    ) {
        if self.is_static
            || self.collision_vertex_limit == 0
            || rigid_bodies.is_empty()
            || self.collision_bindings.is_empty()
        {
            return;
        }
        let margin = (self.effective_spacing * 1.0e-4).max(1.0e-5);
        let gradient = self.binding_gradient;
        // Every vertex in the actual collision LOD is visited. The full
        // render mesh can be much denser because it retains UV/material seams.
        for vertex_index in 0..self.collision_bindings.len() {
            let binding = self.collision_bindings[vertex_index];
            let offset = self.collision_binding_offsets[vertex_index];
            let start = bound_position_from_positions_with_gradient(
                start_positions,
                binding,
                offset,
                start_gradient,
            );
            let mut point =
                bound_position_with_gradient(&self.particles, binding, offset, gradient);
            for body in rigid_bodies {
                let Some(projection) = projection_for_motion(start, point, body, margin) else {
                    continue;
                };
                let delta = projection.point - point;
                if !delta.is_finite() || delta.length_squared() <= 1.0e-14 {
                    continue;
                }
                let changed = distribute_vertex_delta(
                    &mut self.particles,
                    binding,
                    delta,
                    projection.normal,
                    self.variant,
                    &mut self.contact_multipliers,
                    &mut self.contact_multiplier_normals,
                );
                for index in changed {
                    if index == usize::MAX {
                        break;
                    }
                    self.record_contact(
                        index,
                        projection.normal,
                        body,
                        projection.penetration,
                        stats,
                    );
                }
                point += delta;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_particle_delta(
        &mut self,
        index: usize,
        delta: Vec3,
        normal: Vec3,
        penetration: f32,
        body: &Body,
        stats: &mut SoftBodyStats,
    ) {
        if index >= self.particles.len()
            || !delta.is_finite()
            || self.particles[index].inv_mass <= 0.0
        {
            return;
        }
        let inv_mass = self.particles[index].inv_mass;
        let old_position = self.particles[index].position;
        if self.variant == DeformationVariant::VbdMesh && inv_mass > 0.0 {
            // Nonnegative accumulated contact multiplier.  For a frictionless
            // point projection this is algebraically equivalent to applying
            // the positional correction, while retaining the AVBD-style
            // multiplier for subsequent Gauss--Seidel passes.
            let normal_delta = delta.dot(normal);
            if normal_delta > 0.0 && normal.is_finite() {
                let same_normal = self.contact_multiplier_normals[index].dot(normal) > 0.5;
                let old_lambda = if same_normal {
                    self.contact_multipliers[index].max(0.0)
                } else {
                    0.0
                };
                let delta_lambda = normal_delta / inv_mass;
                let new_lambda = (old_lambda + delta_lambda).max(0.0);
                let applied_lambda = (new_lambda - old_lambda).max(0.0);
                let tangential = delta - normal * normal_delta;
                self.particles[index].position =
                    old_position + normal * (applied_lambda * inv_mass) + tangential;
                self.contact_multipliers[index] = new_lambda;
                self.contact_multiplier_normals[index] = normal;
            } else {
                self.particles[index].position = old_position + delta;
            }
        } else {
            self.particles[index].position = old_position + delta;
        }
        if !self.particles[index].position.is_finite() {
            self.particles[index].position = old_position;
            return;
        }
        self.record_contact(index, normal, body, penetration, stats);
    }

    fn record_contact(
        &mut self,
        index: usize,
        normal: Vec3,
        body: &Body,
        penetration: f32,
        stats: &mut SoftBodyStats,
    ) {
        if index >= self.particles.len() || !normal.is_finite() {
            return;
        }
        let point = self.particles[index].position;
        let surface_velocity = body_point_velocity(body, point);
        let friction = if body.friction.is_finite() {
            body.friction.clamp(0.0, 1.0)
        } else {
            0.5
        };
        if !self.contact_active[index] {
            self.contact_active[index] = true;
            self.contact_normals[index] = normal;
            self.contact_surface_velocities[index] = surface_velocity;
            self.contact_frictions[index] = friction;
            self.contact_counts[index] = 1;
        } else {
            self.contact_normals[index] += normal;
            self.contact_surface_velocities[index] += surface_velocity;
            self.contact_frictions[index] = self.contact_frictions[index].max(friction);
            self.contact_counts[index] += 1;
        }
        stats.contacts += 1;
        if penetration.is_finite() {
            stats.max_penetration = stats.max_penetration.max(penetration.abs());
        }
    }

    fn apply_contact_velocity_response(&mut self) {
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if !self.contact_active[index] {
                continue;
            }
            let normal = self.contact_normals[index];
            if !normal.is_finite() || normal.length_squared() <= EPSILON {
                continue;
            }
            let normal = normal.normalize();
            let sample_count = self.contact_counts[index].max(1) as f32;
            let surface_velocity = self.contact_surface_velocities[index] / sample_count;
            let relative = particle.velocity - surface_velocity;
            let normal_component = relative.dot(normal);
            let tangent = relative - normal * normal_component;
            let friction = self.contact_frictions[index].clamp(0.0, 1.0);
            let tangent_retention = (1.0 - friction * 0.35).clamp(0.0, 1.0);
            // Remove relative normal velocity rather than reflecting it.  The
            // surface's normal motion is retained for moving rigid bodies.
            particle.velocity = surface_velocity + tangent * tangent_retention;
            if !particle.velocity.is_finite() {
                particle.velocity = Vec3::ZERO;
            }
        }
    }
}

/// Evaluate a source vertex binding while transporting its rest correction by
/// the local/body affine deformation. A fixed world-space offset is only
/// correct for translation; rotating or flattening would otherwise leave
/// collision vertices behind or below a floor.
fn bound_position_with_gradient(
    particles: &[Particle],
    binding: VertexBinding,
    offset: Vec3,
    gradient: Mat3,
) -> Vec3 {
    let mut weighted = Vec3::ZERO;
    let mut weight_sum = 0.0;
    for (index, weight) in binding.active() {
        if let Some(particle) = particles.get(index) {
            weighted += particle.position * weight;
            weight_sum += weight;
        }
    }
    if weight_sum > EPSILON && (weight_sum - 1.0).abs() > 1.0e-4 {
        weighted /= weight_sum;
    }
    weighted + gradient * offset
}

fn bound_position_from_positions_with_gradient(
    positions: &[Vec3],
    binding: VertexBinding,
    offset: Vec3,
    gradient: Mat3,
) -> Vec3 {
    let mut weighted = Vec3::ZERO;
    let mut weight_sum = 0.0;
    for (index, weight) in binding.active() {
        if let Some(&position) = positions.get(index) {
            weighted += position * weight;
            weight_sum += weight;
        }
    }
    if weight_sum > EPSILON && (weight_sum - 1.0).abs() > 1.0e-4 {
        weighted /= weight_sum;
    }
    weighted + gradient * offset
}

/// Recover an exact rigid transform without relying on a full-rank rest
/// covariance. This matters for planar/line layouts: a pseudo-inverse alone
/// projects away the null-space direction and can distort binding offsets even
/// during a pure translation or rotation.
fn rigid_deformation_gradient(rest: &[Vec3], current: &[Vec3], spacing: f32) -> Option<Mat3> {
    if rest.len() != current.len() || rest.len() < 2 {
        return None;
    }
    let tolerance = (spacing * 1.0e-3).max(1.0e-4);
    let tolerance_squared = tolerance * tolerance;
    let rest_center = rest.iter().copied().sum::<Vec3>() / rest.len() as f32;
    let current_center = current.iter().copied().sum::<Vec3>() / current.len() as f32;
    let origin = rest[0];
    let mut second = None;
    for (index, rest_point) in rest.iter().enumerate().skip(1) {
        let edge = *rest_point - origin;
        if edge.length_squared() > tolerance_squared {
            second = Some((index, edge));
            break;
        }
    }
    let Some((second_index, rest_u)) = second else {
        // Coincident rest points carry no rotational information. Preserve a
        // pure common translation, but do not invent a transform for other
        // motion.
        let translation = current[0] - origin;
        return current
            .iter()
            .zip(rest)
            .all(|(current, rest)| {
                (current - rest - translation).length_squared() <= tolerance_squared
            })
            .then_some(Mat3::IDENTITY);
    };
    let current_u = current[second_index] - current[0];
    if current_u.length_squared() <= tolerance_squared {
        return None;
    }
    let mut third = None;
    for (index, rest_point) in rest.iter().enumerate().skip(1) {
        if index == second_index {
            continue;
        }
        let edge = *rest_point - origin;
        if edge.cross(rest_u).length_squared() > tolerance_squared {
            third = Some((index, edge));
            break;
        }
    }
    let rotation = if let Some((third_index, rest_v)) = third {
        let current_v = current[third_index] - current[0];
        let rest_x = rest_u.normalize();
        let rest_y = rest_v - rest_x * rest_v.dot(rest_x);
        let current_x = current_u.normalize();
        let current_y = current_v - current_x * current_v.dot(current_x);
        if rest_y.length_squared() <= tolerance_squared
            || current_y.length_squared() <= tolerance_squared
        {
            return None;
        }
        let rest_y = rest_y.normalize();
        let current_y = current_y.normalize();
        let rest_z = rest_x.cross(rest_y).normalize();
        let current_z = current_x.cross(current_y).normalize();
        Mat3::from_cols(current_x, current_y, current_z)
            * Mat3::from_cols(rest_x, rest_y, rest_z).transpose()
    } else {
        // A line has one observable axis. Use the minimum-arc rotation and let
        // the all-point check below reject anything that is not rigid.
        Mat3::from_quat(Quat::from_rotation_arc(
            rest_u.normalize(),
            current_u.normalize(),
        ))
    };
    if !mat3_finite(rotation) || (rotation.determinant() - 1.0).abs() > 1.0e-3 {
        return None;
    }
    for (&rest, &current) in rest.iter().zip(current) {
        let expected = current_center + rotation * (rest - rest_center);
        if (current - expected).length_squared() > tolerance_squared {
            return None;
        }
    }
    Some(rotation)
}

/// Least-squares affine map from rest particles to current particles. The
/// pseudo-inverse deliberately permits rank-deficient current configurations,
/// including exact flattening; it is not a volume constraint.
fn deformation_gradient(rest: &[Vec3], current: &[Vec3], spacing: f32) -> Mat3 {
    if rest.len() != current.len() || rest.len() < 2 {
        return Mat3::IDENTITY;
    }
    let count = rest.len() as f32;
    let rest_center = rest.iter().copied().sum::<Vec3>() / count;
    let current_center = current.iter().copied().sum::<Vec3>() / count;
    let mut rest_covariance = Mat3::ZERO;
    let mut current_covariance = Mat3::ZERO;
    for (&rest, &current) in rest.iter().zip(current) {
        let rest_delta = rest - rest_center;
        let current_delta = current - current_center;
        rest_covariance += outer(rest_delta, rest_delta);
        current_covariance += outer(current_delta, rest_delta);
    }
    let covariance_scale = rest_covariance
        .to_cols_array()
        .iter()
        .fold(0.0_f32, |maximum, value| maximum.max(value.abs()));
    if covariance_scale <= EPSILON {
        return Mat3::IDENTITY;
    }
    if rest_covariance.determinant().abs() <= covariance_scale.powi(3) * 1.0e-5
        && let Some(rotation) = rigid_deformation_gradient(rest, current, spacing)
    {
        return rotation;
    }
    let inverse = symmetric_pseudo_inverse(rest_covariance, spacing);
    let gradient = current_covariance * inverse;
    if mat3_finite(gradient)
        && gradient
            .to_cols_array()
            .iter()
            .all(|value| value.abs() < 1.0e6)
    {
        gradient
    } else {
        Mat3::IDENTITY
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GridCell {
    x: i32,
    y: i32,
    z: i32,
}

impl GridCell {
    fn new(point: Vec3, cell_size: f32) -> Option<Self> {
        if !point.is_finite() || !cell_size.is_finite() || cell_size <= 0.0 {
            return None;
        }
        let mut coordinates = [0_i32; 3];
        for axis in 0..3 {
            let coordinate = (point[axis] / cell_size).floor();
            // Avoid float-to-int saturation silently aliasing distant cells.
            if !coordinate.is_finite()
                || coordinate < i32::MIN as f32
                || coordinate >= i32::MAX as f32
            {
                return None;
            }
            coordinates[axis] = coordinate as i32;
        }
        Some(Self {
            x: coordinates[0],
            y: coordinates[1],
            z: coordinates[2],
        })
    }

    fn offset(self, dx: i32, dy: i32, dz: i32) -> Option<Self> {
        Some(Self {
            x: self.x.checked_add(dx)?,
            y: self.y.checked_add(dy)?,
            z: self.z.checked_add(dz)?,
        })
    }

    fn axis(self, axis: usize) -> i32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

/// A deterministic spatial hash used for nearest-particle queries and local
/// constraint enumeration.  Positions are retained so pathological coordinates
/// can use a correct linear fallback without changing binding semantics.
struct ParticleGrid {
    cell_size: f32,
    positions: Vec<Vec3>,
    cells: HashMap<GridCell, Vec<usize>>,
    minimum: GridCell,
    maximum: GridCell,
    linear_fallback: bool,
}

impl ParticleGrid {
    fn new(positions: &[Vec3], cell_size: f32) -> Self {
        let cell_size = if cell_size.is_finite() && cell_size > 0.0 {
            cell_size
        } else {
            1.0
        };
        let mut cells: HashMap<GridCell, Vec<usize>> = HashMap::new();
        let mut minimum = GridCell { x: 0, y: 0, z: 0 };
        let mut maximum = minimum;
        let mut linear_fallback = positions.is_empty();
        for (index, &position) in positions.iter().enumerate() {
            let Some(cell) = GridCell::new(position, cell_size) else {
                linear_fallback = true;
                continue;
            };
            if cells.is_empty() {
                minimum = cell;
                maximum = cell;
            } else {
                minimum.x = minimum.x.min(cell.x);
                minimum.y = minimum.y.min(cell.y);
                minimum.z = minimum.z.min(cell.z);
                maximum.x = maximum.x.max(cell.x);
                maximum.y = maximum.y.max(cell.y);
                maximum.z = maximum.z.max(cell.z);
            }
            cells.entry(cell).or_default().push(index);
        }
        Self {
            cell_size,
            positions: positions.to_vec(),
            cells,
            minimum,
            maximum,
            linear_fallback,
        }
    }

    #[cfg(test)]
    fn nearest(&self, point: Vec3, limit: usize) -> Vec<(f32, usize)> {
        let mut nearest = Vec::with_capacity(limit.min(self.positions.len()));
        self.nearest_into(point, limit, &mut nearest);
        nearest
    }

    fn nearest_into(&self, point: Vec3, limit: usize, nearest: &mut Vec<(f32, usize)>) {
        nearest.clear();
        nearest.reserve(limit.min(self.positions.len()));
        if limit == 0 || self.positions.is_empty() {
            return;
        }
        if self.linear_fallback {
            self.linear_nearest_into(point, limit, nearest);
            return;
        }
        let Some(cell) = GridCell::new(point, self.cell_size) else {
            self.linear_nearest_into(point, limit, nearest);
            return;
        };
        let max_ring = self.max_ring(cell);
        if max_ring > MAX_GRID_RANGE as usize {
            self.linear_nearest_into(point, limit, nearest);
            return;
        }

        for ring in 0..=max_ring as i32 {
            Self::for_each_shell_cell(cell, ring, |neighbor| {
                if let Some(indices) = self.cells.get(&neighbor) {
                    for &index in indices {
                        let distance = (self.positions[index] - point).length_squared();
                        insert_nearest(&mut *nearest, distance, index, limit);
                    }
                }
            });
            if nearest.len() == limit {
                let worst = nearest.last().map(|entry| entry.0).unwrap_or(f32::INFINITY);
                // Every unsearched cell is at least ring * cell_size away
                // from the query cell.  Continue on equality so an equal-
                // distance particle with a lower index is not lost.
                let gap = (ring as f32 * self.cell_size).max(0.0);
                if gap * gap > worst {
                    break;
                }
            }
        }
    }

    fn linear_nearest_into(&self, point: Vec3, limit: usize, nearest: &mut Vec<(f32, usize)>) {
        nearest.clear();
        for (index, &position) in self.positions.iter().enumerate() {
            let distance = (position - point).length_squared();
            insert_nearest(nearest, distance, index, limit);
        }
    }

    fn neighbors_within(&self, point: Vec3, radius: f32) -> Vec<usize> {
        if self.positions.is_empty() || radius.is_nan() || radius < 0.0 {
            return Vec::new();
        }
        if !radius.is_finite() {
            return self.linear_neighbors_within(point, radius);
        }
        if self.linear_fallback {
            return self.linear_neighbors_within(point, radius);
        }
        let Some(cell) = GridCell::new(point, self.cell_size) else {
            return self.linear_neighbors_within(point, radius);
        };
        let range = (radius / self.cell_size).ceil();
        if !range.is_finite() || range > MAX_GRID_RANGE as f32 {
            return self.linear_neighbors_within(point, radius);
        }
        // At least one neighboring cell is needed even for a radius smaller
        // than a cell: adjacent cells can still contain points within radius.
        let range = range.max(1.0) as i32;
        let radius_squared = radius * radius;
        let mut result = Vec::new();
        for dx in -range..=range {
            for dy in -range..=range {
                for dz in -range..=range {
                    if let Some(neighbor) = cell.offset(dx, dy, dz)
                        && let Some(indices) = self.cells.get(&neighbor)
                    {
                        for &index in indices {
                            if (self.positions[index] - point).length_squared() <= radius_squared {
                                result.push(index);
                            }
                        }
                    }
                }
            }
        }
        result
    }

    fn linear_neighbors_within(&self, point: Vec3, radius: f32) -> Vec<usize> {
        let radius_squared = radius * radius;
        self.positions
            .iter()
            .enumerate()
            .filter_map(|(index, &position)| {
                ((position - point).length_squared() <= radius_squared).then_some(index)
            })
            .collect()
    }

    fn max_ring(&self, cell: GridCell) -> usize {
        let mut maximum = 0_i64;
        for axis in 0..3 {
            let query = cell.axis(axis) as i64;
            let minimum = self.minimum.axis(axis) as i64;
            let maximum_cell = self.maximum.axis(axis) as i64;
            maximum = maximum
                .max((query - minimum).abs())
                .max((query - maximum_cell).abs());
        }
        maximum.min(i32::MAX as i64) as usize
    }

    /// Visit each cell in one Chebyshev shell exactly once.  The six faces
    /// avoid the cubic amount of empty-cell work caused by testing a full cube
    /// and discarding its interior at every expansion step.
    fn for_each_shell_cell<F>(center: GridCell, ring: i32, mut visit: F)
    where
        F: FnMut(GridCell),
    {
        if ring == 0 {
            visit(center);
            return;
        }
        let mut visit_offset = |dx: i32, dy: i32, dz: i32| {
            if let Some(cell) = center.offset(dx, dy, dz) {
                visit(cell);
            }
        };
        // z faces include their complete squares.
        for dx in -ring..=ring {
            for dy in -ring..=ring {
                visit_offset(dx, dy, -ring);
                visit_offset(dx, dy, ring);
            }
        }
        // y faces exclude the already visited z edges.
        for dx in -ring..=ring {
            for dz in (-ring + 1)..=(ring - 1) {
                visit_offset(dx, -ring, dz);
                visit_offset(dx, ring, dz);
            }
        }
        // x faces exclude both previously visited edge families.
        for dy in (-ring + 1)..=(ring - 1) {
            for dz in (-ring + 1)..=(ring - 1) {
                visit_offset(-ring, dy, dz);
                visit_offset(ring, dy, dz);
            }
        }
    }
}

fn insert_nearest(nearest: &mut Vec<(f32, usize)>, distance: f32, index: usize, limit: usize) {
    if limit == 0 || nearest.iter().any(|(_, existing)| *existing == index) {
        return;
    }
    if nearest.len() == limit {
        let &(worst_distance, worst_index) = nearest
            .last()
            .expect("a full nearest-particle list has a last entry");
        let ordering = distance
            .total_cmp(&worst_distance)
            .then_with(|| index.cmp(&worst_index));
        if !ordering.is_lt() {
            return;
        }
    }
    let position = nearest.partition_point(|(other_distance, other_index)| {
        other_distance
            .total_cmp(&distance)
            .then_with(|| other_index.cmp(&index))
            .is_lt()
    });
    nearest.insert(position, (distance, index));
    if nearest.len() > limit {
        nearest.pop();
    }
}

fn bind_vertex(
    vertex: Vec3,
    particles: &[Vec3],
    spacing: f32,
    grid: &ParticleGrid,
    nearest_storage: &mut Vec<(f32, usize)>,
) -> VertexBinding {
    // Keep only a small, distance-sorted candidate set.  In particular, do
    // not allocate and globally sort one entry per particle for every source
    // vertex in a dense GLB.  The caller reuses this small vector.
    grid.nearest_into(vertex, 8, nearest_storage);
    let nearest = nearest_storage;
    if nearest.is_empty() {
        return VertexBinding {
            indices: [u32::MAX; 4],
            weights: [0.0; 4],
            count: 0,
        };
    }
    if nearest[0].0 <= 1.0e-12 {
        return VertexBinding {
            indices: [nearest[0].1 as u32, u32::MAX, u32::MAX, u32::MAX],
            weights: [1.0, 0.0, 0.0, 0.0],
            count: 1,
        };
    }

    // Try a bounded set of local affine/barycentric bindings first.  Unlike
    // inverse-distance interpolation, these reproduce the source vertex at
    // rest without a fixed offset, so affine deformation (including
    // flattening) is preserved.  The set contains all triples among the four
    // closest particles and at most two additional tetrahedra; the fixed-rest
    // fallback below handles vertices outside this local span.
    let mut nearby_storage = [0_usize; 6];
    let nearby_count = nearest.len().min(nearby_storage.len());
    for (slot, (_, index)) in nearest.iter().take(nearby_count).enumerate() {
        nearby_storage[slot] = *index;
    }
    let nearby = &nearby_storage[..nearby_count];
    let mut candidates = [([0_usize; 4], 0_usize); 7];
    let mut candidate_count = 0;
    {
        let mut push_candidate = |indices: &[usize]| {
            if candidate_count >= candidates.len()
                || !(2..=MAX_BINDING_PARTICLES).contains(&indices.len())
            {
                return;
            }
            let mut storage = [0_usize; 4];
            storage[..indices.len()].copy_from_slice(indices);
            candidates[candidate_count] = (storage, indices.len());
            candidate_count += 1;
        };
        if nearby.len() == 2 {
            push_candidate(&[nearby[0], nearby[1]]);
        }
        if nearby.len() >= 3 {
            let count = nearby.len().min(4);
            for a in 0..count {
                for b in (a + 1)..count {
                    for c in (b + 1)..count {
                        push_candidate(&[nearby[a], nearby[b], nearby[c]]);
                    }
                }
            }
        }
        if nearby.len() >= 4 {
            push_candidate(&[nearby[0], nearby[1], nearby[2], nearby[3]]);
            for d in 4..nearby.len() {
                push_candidate(&[nearby[0], nearby[1], nearby[2], nearby[d]]);
            }
        }
    }

    let tolerance = (spacing * 1.0e-3).max(1.0e-5);
    let mut best: Option<(u8, f32, VertexBinding)> = None;
    for (storage, count) in candidates.iter().take(candidate_count) {
        let Some((binding, residual, negative_weight)) =
            affine_binding(vertex, particles, &storage[..*count], spacing)
        else {
            continue;
        };
        if residual > tolerance {
            continue;
        }
        let negative_rank = if negative_weight <= 1.0e-3 { 0 } else { 1 };
        // A nearly exact nonnegative local binding avoids evaluating the
        // remaining candidates on the common path.  Less exact candidates are
        // still compared so the bounded search does not degrade accuracy.
        if negative_rank == 0 && residual <= tolerance * 0.01 {
            return binding;
        }
        let replace = best.as_ref().is_none_or(|(rank, best_residual, _)| {
            negative_rank < *rank || (negative_rank == *rank && residual < *best_residual)
        });
        if replace {
            best = Some((negative_rank, residual, binding));
        }
    }
    if let Some((_, _, binding)) = best
        && binding
            .active()
            .all(|(_, weight)| (-1.0e-4..=1.0001).contains(&weight))
    {
        // Do not extrapolate a surface vertex far outside the particle convex
        // hull. Signed affine weights can put a render/collision vertex below
        // a floor even when every particle is correctly supported.
        return binding;
    }

    // Fallback for a vertex outside the span of the nearby particle set.  The
    // caller stores the small rest correction needed by this approximation.
    inverse_distance_binding(&nearest[..nearest.len().min(4)], spacing)
}

fn affine_binding(
    vertex: Vec3,
    particles: &[Vec3],
    indices: &[usize],
    spacing: f32,
) -> Option<(VertexBinding, f32, f32)> {
    if indices.len() < 2 || indices.len() > MAX_BINDING_PARTICLES {
        return None;
    }
    let origin = *particles.get(indices[0])?;
    let mut edges = [Vec3::ZERO; 3];
    for slot in 1..indices.len() {
        edges[slot - 1] = *particles.get(indices[slot])? - origin;
    }
    let mut gram = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            gram[row][column] = edges[row].dot(edges[column]);
        }
    }
    let gram_matrix = Mat3::from_rows(
        Vec3::from_array(gram[0]),
        Vec3::from_array(gram[1]),
        Vec3::from_array(gram[2]),
    );
    let inverse = symmetric_pseudo_inverse(gram_matrix, spacing);
    let delta = vertex - origin;
    let rhs = Vec3::new(
        edges[0].dot(delta),
        edges[1].dot(delta),
        edges[2].dot(delta),
    );
    let lambda = inverse * rhs;
    let mut lambda_array = [lambda.x, lambda.y, lambda.z];
    for value in lambda_array.iter_mut().skip(indices.len() - 1) {
        *value = 0.0;
    }
    let mut binding = VertexBinding {
        indices: [u32::MAX; 4],
        weights: [0.0; 4],
        count: indices.len(),
    };
    for (slot, &index) in indices.iter().enumerate() {
        binding.indices[slot] = index as u32;
    }
    binding.weights[0] = 1.0 - lambda_array[..indices.len() - 1].iter().sum::<f32>();
    binding.weights[1..indices.len()].copy_from_slice(&lambda_array[..indices.len() - 1]);
    if binding.weights[..indices.len()]
        .iter()
        .any(|weight| !weight.is_finite() || weight.abs() > 1.0e4)
    {
        return None;
    }
    let sum: f32 = binding.weights[..indices.len()].iter().sum();
    if !sum.is_finite() || sum.abs() <= EPSILON {
        return None;
    }
    for weight in &mut binding.weights[..indices.len()] {
        *weight /= sum;
    }
    let correction = 1.0 - binding.weights[..indices.len()].iter().sum::<f32>();
    binding.weights[indices.len() - 1] += correction;
    let mut weighted = Vec3::ZERO;
    for (slot, &index) in indices.iter().enumerate() {
        weighted += particles[index] * binding.weights[slot];
    }
    let residual = (weighted - vertex).length();
    if !residual.is_finite() {
        return None;
    }
    let negative_weight = binding.weights[..indices.len()]
        .iter()
        .filter(|weight| **weight < 0.0)
        .map(|weight| -*weight)
        .sum::<f32>();
    Some((binding, residual, negative_weight))
}

fn inverse_distance_binding(nearest: &[(f32, usize)], spacing: f32) -> VertexBinding {
    let count = nearest.len().min(MAX_BINDING_PARTICLES);
    let mut binding = VertexBinding {
        indices: [u32::MAX; 4],
        weights: [0.0; 4],
        count,
    };
    let regularizer = (spacing * spacing * 1.0e-4).max(1.0e-12);
    let mut sum = 0.0;
    for (slot, (distance_squared, index)) in nearest.iter().enumerate().take(count) {
        let weight = 1.0 / (distance_squared.max(0.0) + regularizer);
        binding.indices[slot] = *index as u32;
        binding.weights[slot] = weight;
        sum += weight;
    }
    if !sum.is_finite() || sum <= 0.0 {
        binding.weights = [0.0; 4];
        binding.weights[0] = 1.0;
        return binding;
    }
    for slot in 0..count {
        binding.weights[slot] /= sum;
    }
    let used_sum: f32 = binding.weights[..count].iter().sum();
    binding.weights[count - 1] += 1.0 - used_sum;
    binding
}

#[derive(Clone, Copy, Debug)]
struct GeneratedParticle {
    position: Vec3,
    surface: bool,
}

struct ParticleWelder {
    epsilon: f32,
    particles: Vec<GeneratedParticle>,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl ParticleWelder {
    fn new(spacing: f32) -> Self {
        Self {
            epsilon: (spacing * 0.08).max(1.0e-5),
            particles: Vec::new(),
            cells: HashMap::new(),
        }
    }

    fn cell(point: Vec3, epsilon: f32) -> (i32, i32, i32) {
        (
            (point.x / epsilon).floor() as i32,
            (point.y / epsilon).floor() as i32,
            (point.z / epsilon).floor() as i32,
        )
    }

    fn add(&mut self, position: Vec3, surface: bool) {
        if !position.is_finite() {
            return;
        }
        let cell = Self::cell(position, self.epsilon);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = (
                        cell.0.saturating_add(dx),
                        cell.1.saturating_add(dy),
                        cell.2.saturating_add(dz),
                    );
                    if let Some(indices) = self.cells.get(&key) {
                        for &index in indices {
                            if (self.particles[index].position - position).length_squared()
                                <= self.epsilon * self.epsilon
                            {
                                self.particles[index].surface |= surface;
                                return;
                            }
                        }
                    }
                }
            }
        }
        let index = self.particles.len();
        self.particles.push(GeneratedParticle { position, surface });
        self.cells.entry(cell).or_default().push(index);
    }

    fn into_particles(self) -> Vec<GeneratedParticle> {
        self.particles
    }
}

fn generate_layout(
    mesh: &MeshData,
    settings: &DeformationSettings,
    triangle_bvh: &TriangleBvh,
) -> Result<(Vec<GeneratedParticle>, f32), String> {
    let (minimum, maximum) = mesh
        .bounds()
        .ok_or_else(|| "mesh bounds must be finite".to_string())?;
    let closed = is_closed_mesh(mesh);
    let mut spacing = settings.target_spacing;
    // A lattice with a million cells along even one axis cannot be made
    // useful by the particle cap.  Reject it before float-to-int conversions
    // or range iteration can overflow; ordinary dense assets still use the
    // coarsening path below.
    let extent = maximum - minimum;
    for axis in 0..3 {
        let ratio = extent[axis].max(0.0) as f64 / spacing as f64;
        if !ratio.is_finite() || ratio > 1_000_000.0 {
            return Err("target spacing is too small for the mesh bounds and particle cap".into());
        }
    }
    let mut last_layout: Option<(Vec<GeneratedParticle>, f32)> = None;

    for _ in 0..12 {
        // Estimate before visiting triangles.  Besides bounding pathological
        // runtime, this makes the decision independent of triangle order and
        // tessellation.  The final layout is still checked against the hard cap.
        // Triangle AABBs are expanded by the surface band and one lattice
        // cell on each side.  Include that padding in the estimate so the
        // absence of an early, order-dependent cutoff cannot cause a runtime
        // blow-up.
        let padding = Vec3::splat(spacing * 2.0);
        let estimate = grid_estimate(minimum - padding, maximum + padding, spacing);
        let budget = settings.max_particles.saturating_mul(8).max(256);
        if estimate > budget {
            let factor = (estimate as f32 / (settings.max_particles as f32 * 2.0))
                .powf(1.0 / 3.0)
                .max(1.2);
            spacing *= factor;
            if !spacing.is_finite() {
                break;
            }
            continue;
        }
        match generate_at_spacing(
            mesh,
            minimum,
            maximum,
            closed,
            spacing,
            settings.max_particles,
            triangle_bvh,
        ) {
            Some(mut layout) if layout.len() <= settings.max_particles => {
                canonicalize_layout(&mut layout);
                return Ok((layout, spacing));
            }
            Some(mut layout) => {
                canonicalize_layout(&mut layout);
                let factor = ((layout.len() as f32 / settings.max_particles as f32).max(1.0))
                    .powf(1.0 / 3.0)
                    * 1.08;
                last_layout = Some((layout, spacing));
                spacing *= factor.max(1.08);
            }
            None => spacing *= 1.5,
        }
        if !spacing.is_finite() || spacing <= 0.0 {
            break;
        }
    }

    let (layout, spacing) = match last_layout {
        Some((layout, spacing)) => (layout, spacing),
        None => (
            fallback_layout(mesh, spacing, closed, triangle_bvh),
            spacing,
        ),
    };
    let layout = thin_layout(layout, settings.max_particles);
    Ok((layout, spacing))
}

fn grid_estimate(minimum: Vec3, maximum: Vec3, spacing: f32) -> usize {
    if !minimum.is_finite() || !maximum.is_finite() || !spacing.is_finite() || spacing <= 0.0 {
        return usize::MAX;
    }
    let extent = maximum - minimum;
    let mut estimate = 1.0_f64;
    for axis in 0..3 {
        let length = extent[axis].max(0.0) as f64;
        let count = (length / spacing as f64).ceil();
        // Do not let a float-to-integer cast saturate and then overflow when
        // adding the lattice endpoint.  An impossible estimate simply makes
        // the layout generator coarsen its spacing and retry.
        if !count.is_finite() || count < 0.0 || count >= usize::MAX as f64 {
            return usize::MAX;
        }
        let Some(count) = (count as usize).checked_add(1) else {
            return usize::MAX;
        };
        if estimate > (usize::MAX as f64) / (count as f64) {
            return usize::MAX;
        }
        estimate *= count as f64;
    }
    estimate as usize
}

fn generate_at_spacing(
    mesh: &MeshData,
    minimum: Vec3,
    maximum: Vec3,
    closed: bool,
    spacing: f32,
    max_particles: usize,
    triangle_bvh: &TriangleBvh,
) -> Option<Vec<GeneratedParticle>> {
    if !spacing.is_finite() || spacing <= 0.0 {
        return None;
    }
    let mut welder = ParticleWelder::new(spacing);
    let mut visited_candidates = HashSet::new();
    let band = spacing * 0.75;

    // Project a global lattice onto each triangle.  The lattice is anchored to
    // the complete mesh bounds, not to a triangle, so subdividing a source
    // triangle does not change the underlying sample positions.
    for triangle in &mesh.triangles {
        let a = mesh.vertices[triangle[0] as usize];
        let b = mesh.vertices[triangle[1] as usize];
        let c = mesh.vertices[triangle[2] as usize];
        let triangle_min = a.min(b).min(c) - Vec3::splat(band);
        let triangle_max = a.max(b).max(c) + Vec3::splat(band);
        let ranges = lattice_range_tuple(minimum, triangle_min, triangle_max, spacing)?;
        for x in ranges[0].0..=ranges[0].1 {
            for y in ranges[1].0..=ranges[1].1 {
                for z in ranges[2].0..=ranges[2].1 {
                    if !visited_candidates.insert((x, y, z)) {
                        continue;
                    }
                    let point = minimum
                        + Vec3::new(x as f32 * spacing, y as f32 * spacing, z as f32 * spacing);
                    // Always use the closest point on the complete mesh.  Using
                    // only the current triangle would move samples differently
                    // when a shared edge is subdivided.
                    let (closest, distance) = triangle_bvh.closest_point(point);
                    if distance <= band {
                        welder.add(closest, true);
                    }
                }
            }
        }
    }

    if closed {
        // Interior samples are kept only away from the surface band.  Surface
        // samples above provide the actual boundary representation.
        let ranges = lattice_range_tuple(minimum, minimum, maximum, spacing)?;
        for x in ranges[0].0..=ranges[0].1 {
            for y in ranges[1].0..=ranges[1].1 {
                for z in ranges[2].0..=ranges[2].1 {
                    let point = minimum
                        + Vec3::new(x as f32 * spacing, y as f32 * spacing, z as f32 * spacing);
                    if !(point.cmpge(minimum).all() && point.cmple(maximum).all()) {
                        continue;
                    }
                    if !point_in_mesh(point, triangle_bvh) {
                        continue;
                    }
                    let (_, distance) = triangle_bvh.closest_point(point);
                    if distance > band {
                        welder.add(point, false);
                    }
                }
            }
        }
    }

    let mut layout = welder.into_particles();
    if layout.is_empty() {
        layout = fallback_layout(mesh, spacing, closed, triangle_bvh);
    }
    if layout.len() < 2 && max_particles >= 2 {
        let center = (minimum + maximum) * 0.5;
        let center = if closed {
            center
        } else {
            triangle_bvh.closest_point(center).0
        };
        if !layout
            .iter()
            .any(|p| (p.position - center).length_squared() < 1.0e-10)
        {
            layout.push(GeneratedParticle {
                position: center,
                surface: !closed,
            });
        }
    }
    Some(layout)
}

/// Return inclusive integer ranges for a box in lattice coordinates.
fn lattice_range_tuple(
    origin: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    spacing: f32,
) -> Option<[(i32, i32); 3]> {
    let mut result = [(0, 0); 3];
    for axis in 0..3 {
        // Use f64 for the subtraction and division.  Saturating casts here
        // can otherwise turn an invalid tiny-spacing range into a multi-
        // billion-iteration loop (or overflow the endpoint adjustment).
        let low = ((minimum[axis] as f64 - origin[axis] as f64) / spacing as f64).floor();
        let high = ((maximum[axis] as f64 - origin[axis] as f64) / spacing as f64).ceil();
        if !low.is_finite()
            || !high.is_finite()
            || low < i32::MIN as f64 + 1.0
            || high > i32::MAX as f64 - 1.0
        {
            return None;
        }
        let low = (low as i32).checked_sub(1)?;
        let high = (high as i32).checked_add(1)?;
        if low > high {
            return None;
        }
        result[axis] = (low, high);
    }
    Some(result)
}

fn fallback_layout(
    mesh: &MeshData,
    spacing: f32,
    closed: bool,
    triangle_bvh: &TriangleBvh,
) -> Vec<GeneratedParticle> {
    let Some((minimum, maximum)) = mesh.bounds() else {
        return Vec::new();
    };
    let mut welder = ParticleWelder::new(spacing);
    // Use geometric bounds samples rather than source vertices/centroids.  The
    // latter would make even the coarse fallback depend on tessellation.
    for x in [minimum.x, maximum.x] {
        for y in [minimum.y, maximum.y] {
            for z in [minimum.z, maximum.z] {
                let corner = Vec3::new(x, y, z);
                welder.add(triangle_bvh.closest_point(corner).0, true);
            }
        }
    }
    let center = (minimum + maximum) * 0.5;
    if closed && point_in_mesh(center, triangle_bvh) {
        welder.add(center, false);
    } else {
        welder.add(triangle_bvh.closest_point(center).0, true);
    }
    welder.into_particles()
}

fn canonicalize_layout(layout: &mut [GeneratedParticle]) {
    layout.sort_by(|a, b| {
        a.position
            .x
            .total_cmp(&b.position.x)
            .then_with(|| a.position.y.total_cmp(&b.position.y))
            .then_with(|| a.position.z.total_cmp(&b.position.z))
            .then_with(|| a.surface.cmp(&b.surface))
    });
}

fn thin_layout(mut layout: Vec<GeneratedParticle>, maximum: usize) -> Vec<GeneratedParticle> {
    canonicalize_layout(&mut layout);
    if layout.len() <= maximum || maximum == 0 {
        return layout;
    }
    let mut selected = Vec::with_capacity(maximum);
    let mut selected_flags = vec![false; layout.len()];
    let mut minimum_distances = vec![f32::INFINITY; layout.len()];
    for _ in 0..maximum {
        let next = if selected.is_empty() {
            0
        } else {
            (0..layout.len())
                .filter(|index| !selected_flags[*index])
                .max_by(|a, b| {
                    minimum_distances[*a]
                        .total_cmp(&minimum_distances[*b])
                        .then_with(|| b.cmp(a))
                })
                .unwrap_or(0)
        };
        selected_flags[next] = true;
        selected.push(next);
        for (index, particle) in layout.iter().enumerate() {
            let distance = (particle.position - layout[next].position).length_squared();
            minimum_distances[index] = minimum_distances[index].min(distance);
        }
    }
    selected.sort_unstable();
    selected.into_iter().map(|index| layout[index]).collect()
}

fn is_closed_mesh(mesh: &MeshData) -> bool {
    let Some((minimum, maximum)) = mesh.bounds() else {
        return false;
    };
    let extent = (maximum - minimum).max_element().max(1.0);
    let epsilon = (extent * 1.0e-5).max(1.0e-6);
    let mut unique_vertices: Vec<Vec3> = Vec::new();
    let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    let mut welded = vec![0_usize; mesh.vertices.len()];
    for (vertex_index, &vertex) in mesh.vertices.iter().enumerate() {
        let cell = ParticleWelder::cell(vertex, epsilon);
        let mut found = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(indices) = cells.get(&(
                        cell.0.saturating_add(dx),
                        cell.1.saturating_add(dy),
                        cell.2.saturating_add(dz),
                    )) {
                        for &index in indices {
                            if (unique_vertices[index] - vertex).length_squared()
                                <= epsilon * epsilon
                            {
                                found = Some(index);
                                break;
                            }
                        }
                    }
                }
            }
        }
        let index = found.unwrap_or_else(|| {
            let index = unique_vertices.len();
            unique_vertices.push(vertex);
            cells.entry(cell).or_default().push(index);
            index
        });
        welded[vertex_index] = index;
    }

    let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
    for triangle in &mesh.triangles {
        let ids = [
            welded[triangle[0] as usize],
            welded[triangle[1] as usize],
            welded[triangle[2] as usize],
        ];
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            *edges
                .entry(if a < b { (a, b) } else { (b, a) })
                .or_default() += 1;
        }
    }
    !edges.is_empty() && edges.values().all(|count| *count == 2)
}

#[derive(Clone, Debug)]
struct BvhTriangle {
    vertices: [Vec3; 3],
    ab: Vec3,
    ac: Vec3,
    normal: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    centroid: Vec3,
}

#[derive(Clone, Copy, Debug)]
enum BvhNodeKind {
    Leaf { start: usize, count: usize },
    Inner { left: usize, right: usize },
}

#[derive(Clone, Debug)]
struct BvhNode {
    minimum: Vec3,
    maximum: Vec3,
    kind: BvhNodeKind,
}

/// A median-split triangle BVH.  Triangle indices in `order` are reordered by
/// the build, while `triangles` remains in source order so exact closest-point
/// ties and the winding-number fallback retain their original determinism.
struct TriangleBvh {
    triangles: Vec<BvhTriangle>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
    root: Option<usize>,
}

impl TriangleBvh {
    fn new(mesh: &MeshData) -> Self {
        let triangles = mesh
            .triangles
            .iter()
            .map(|triangle| {
                let a = mesh.vertices[triangle[0] as usize];
                let b = mesh.vertices[triangle[1] as usize];
                let c = mesh.vertices[triangle[2] as usize];
                let minimum = a.min(b).min(c);
                let maximum = a.max(b).max(c);
                let mut centroid = (a + b + c) / 3.0;
                if !centroid.is_finite() {
                    centroid = if (minimum + maximum).is_finite() {
                        (minimum + maximum) * 0.5
                    } else {
                        a
                    };
                }
                let ab = b - a;
                let ac = c - a;
                BvhTriangle {
                    vertices: [a, b, c],
                    ab,
                    ac,
                    normal: ab.cross(ac),
                    minimum,
                    maximum,
                    centroid,
                }
            })
            .collect::<Vec<_>>();
        let mut order = (0..triangles.len()).collect::<Vec<_>>();
        let mut nodes = Vec::with_capacity(triangles.len() / BVH_LEAF_SIZE * 2 + 1);
        let order_len = order.len();
        let root = if order.is_empty() {
            None
        } else {
            Some(Self::build_node(
                &triangles, &mut order, 0, order_len, &mut nodes,
            ))
        };
        Self {
            triangles,
            order,
            nodes,
            root,
        }
    }

    fn build_node(
        triangles: &[BvhTriangle],
        order: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut minimum = Vec3::splat(f32::INFINITY);
        let mut maximum = Vec3::splat(f32::NEG_INFINITY);
        let mut centroid_minimum = minimum;
        let mut centroid_maximum = maximum;
        for &triangle_index in &order[start..end] {
            let triangle = &triangles[triangle_index];
            minimum = minimum.min(triangle.minimum);
            maximum = maximum.max(triangle.maximum);
            centroid_minimum = centroid_minimum.min(triangle.centroid);
            centroid_maximum = centroid_maximum.max(triangle.centroid);
        }
        let centroid_extent = centroid_maximum - centroid_minimum;
        let axis =
            if centroid_extent.x >= centroid_extent.y && centroid_extent.x >= centroid_extent.z {
                0
            } else if centroid_extent.y >= centroid_extent.z {
                1
            } else {
                2
            };
        order[start..end].sort_unstable_by(|left, right| {
            triangles[*left].centroid[axis]
                .total_cmp(&triangles[*right].centroid[axis])
                .then_with(|| left.cmp(right))
        });

        // A small relative pad makes ray/AABB tests conservative at shared
        // edges and also prevents rounding from incorrectly pruning a closest
        // triangle.  It does not alter the exact triangle intersection tests.
        let extent = (maximum - minimum).max_element().max(0.0);
        let padding = Vec3::splat(1.0e-6 * (1.0 + extent));
        let node_minimum = minimum - padding;
        let node_maximum = maximum + padding;
        if end - start <= BVH_LEAF_SIZE {
            let index = nodes.len();
            nodes.push(BvhNode {
                minimum: node_minimum,
                maximum: node_maximum,
                kind: BvhNodeKind::Leaf {
                    start,
                    count: end - start,
                },
            });
            return index;
        }

        let middle = start + (end - start) / 2;
        let left = Self::build_node(triangles, order, start, middle, nodes);
        let right = Self::build_node(triangles, order, middle, end, nodes);
        let index = nodes.len();
        nodes.push(BvhNode {
            minimum: node_minimum,
            maximum: node_maximum,
            kind: BvhNodeKind::Inner { left, right },
        });
        index
    }

    fn closest_point(&self, point: Vec3) -> (Vec3, f32) {
        let Some(root) = self.root else {
            return (point, f32::INFINITY);
        };
        let mut best_point = point;
        let mut best_distance_squared = f32::INFINITY;
        let mut best_triangle = usize::MAX;
        // Median splitting gives logarithmic depth.  A fixed stack avoids a
        // heap allocation for every lattice candidate; the linear fallback is
        // only a defensive guard for an unexpectedly deep tree.
        let mut stack = [0_usize; BVH_STACK_CAPACITY];
        let mut stack_len = 1;
        stack[0] = root;
        while stack_len > 0 {
            stack_len -= 1;
            let node = &self.nodes[stack[stack_len]];
            if !node_may_be_closer(point, node, best_distance_squared) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    for &triangle_index in &self.order[start..start + count] {
                        let triangle = &self.triangles[triangle_index];
                        if !aabb_may_be_closer(
                            point,
                            triangle.minimum,
                            triangle.maximum,
                            best_distance_squared,
                        ) {
                            continue;
                        }
                        let [a, b, c] = triangle.vertices;
                        let closest = closest_point_on_triangle_precomputed(
                            point,
                            a,
                            b,
                            c,
                            triangle.ab,
                            triangle.ac,
                            triangle.normal,
                        );
                        let distance_squared = (closest - point).length_squared();
                        if distance_squared < best_distance_squared
                            || (distance_squared == best_distance_squared
                                && distance_squared.is_finite()
                                && triangle_index < best_triangle)
                        {
                            best_distance_squared = distance_squared;
                            best_point = closest;
                            best_triangle = triangle_index;
                        }
                    }
                }
                BvhNodeKind::Inner { left, right } => {
                    if stack_len + 2 > BVH_STACK_CAPACITY {
                        return self.closest_point_linear(point);
                    }
                    stack[stack_len] = right;
                    stack[stack_len + 1] = left;
                    stack_len += 2;
                }
            }
        }
        (best_point, best_distance_squared.sqrt())
    }

    fn closest_point_linear(&self, point: Vec3) -> (Vec3, f32) {
        let mut best_point = point;
        let mut best_distance_squared = f32::INFINITY;
        let mut best_triangle = usize::MAX;
        for (triangle_index, triangle) in self.triangles.iter().enumerate() {
            let [a, b, c] = triangle.vertices;
            let closest = closest_point_on_triangle_precomputed(
                point,
                a,
                b,
                c,
                triangle.ab,
                triangle.ac,
                triangle.normal,
            );
            let distance_squared = (closest - point).length_squared();
            if distance_squared < best_distance_squared
                || (distance_squared == best_distance_squared
                    && distance_squared.is_finite()
                    && triangle_index < best_triangle)
            {
                best_distance_squared = distance_squared;
                best_point = closest;
                best_triangle = triangle_index;
            }
        }
        (best_point, best_distance_squared.sqrt())
    }

    fn ray_crossings(&self, point: Vec3, direction: Vec3) -> (usize, bool) {
        let mut distances = Vec::new();
        let mut ambiguous = false;
        let Some(root) = self.root else {
            return (0, false);
        };
        let mut stack = [0_usize; BVH_STACK_CAPACITY];
        let mut stack_len = 1;
        stack[0] = root;
        while stack_len > 0 {
            stack_len -= 1;
            let node = &self.nodes[stack[stack_len]];
            if !ray_aabb_may_hit(point, direction, node.minimum, node.maximum) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    for &triangle_index in &self.order[start..start + count] {
                        let triangle = &self.triangles[triangle_index];
                        let a = triangle.vertices[0];
                        let edge1 = triangle.ab;
                        let edge2 = triangle.ac;
                        let pvec = direction.cross(edge2);
                        let determinant = edge1.dot(pvec);
                        if determinant.abs() <= 1.0e-8 {
                            continue;
                        }
                        let inverse = 1.0 / determinant;
                        let tvec = point - a;
                        let u = tvec.dot(pvec) * inverse;
                        let qvec = tvec.cross(edge1);
                        let v = direction.dot(qvec) * inverse;
                        if u < -1.0e-5 || v < -1.0e-5 || u + v > 1.0 + 1.0e-5 {
                            continue;
                        }
                        if u.abs() <= 1.0e-5 || v.abs() <= 1.0e-5 || (u + v - 1.0).abs() <= 1.0e-5 {
                            ambiguous = true;
                        }
                        let distance = edge2.dot(qvec) * inverse;
                        if distance > 1.0e-5 && distance.is_finite() {
                            distances.push(distance);
                        }
                    }
                }
                BvhNodeKind::Inner { left, right } => {
                    if stack_len + 2 > BVH_STACK_CAPACITY {
                        // This is not expected for a balanced BVH, but retain
                        // correctness rather than dropping ray hits.
                        return self.ray_crossings_linear(point, direction);
                    }
                    stack[stack_len] = right;
                    stack[stack_len + 1] = left;
                    stack_len += 2;
                }
            }
        }
        finish_ray_crossings(distances, ambiguous)
    }

    fn ray_crossings_linear(&self, point: Vec3, direction: Vec3) -> (usize, bool) {
        let mut distances = Vec::new();
        let mut ambiguous = false;
        for triangle in &self.triangles {
            let a = triangle.vertices[0];
            let edge1 = triangle.ab;
            let edge2 = triangle.ac;
            let pvec = direction.cross(edge2);
            let determinant = edge1.dot(pvec);
            if determinant.abs() <= 1.0e-8 {
                continue;
            }
            let inverse = 1.0 / determinant;
            let tvec = point - a;
            let u = tvec.dot(pvec) * inverse;
            let qvec = tvec.cross(edge1);
            let v = direction.dot(qvec) * inverse;
            if u < -1.0e-5 || v < -1.0e-5 || u + v > 1.0 + 1.0e-5 {
                continue;
            }
            if u.abs() <= 1.0e-5 || v.abs() <= 1.0e-5 || (u + v - 1.0).abs() <= 1.0e-5 {
                ambiguous = true;
            }
            let distance = edge2.dot(qvec) * inverse;
            if distance > 1.0e-5 && distance.is_finite() {
                distances.push(distance);
            }
        }
        finish_ray_crossings(distances, ambiguous)
    }
}

fn node_may_be_closer(point: Vec3, node: &BvhNode, best_distance_squared: f32) -> bool {
    aabb_may_be_closer(point, node.minimum, node.maximum, best_distance_squared)
}

#[inline]
fn aabb_may_be_closer(
    point: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    best_distance_squared: f32,
) -> bool {
    let closest = point.clamp(minimum, maximum);
    let lower_bound = (closest - point).length_squared();
    let tolerance = 1.0e-10 * (1.0 + best_distance_squared);
    // NaNs cause a conservative traversal rather than an incorrect prune.
    if lower_bound.is_nan() || best_distance_squared.is_nan() {
        return true;
    }
    lower_bound <= best_distance_squared + tolerance
}

fn ray_aabb_may_hit(point: Vec3, direction: Vec3, minimum: Vec3, maximum: Vec3) -> bool {
    let mut near = 0.0_f32;
    let mut far = f32::INFINITY;
    for axis in 0..3 {
        let origin = point[axis];
        let direction = direction[axis];
        if direction.abs() <= 1.0e-12 {
            if origin < minimum[axis] || origin > maximum[axis] {
                return false;
            }
            continue;
        }
        let inverse = 1.0 / direction;
        let mut first = (minimum[axis] - origin) * inverse;
        let mut second = (maximum[axis] - origin) * inverse;
        if first > second {
            std::mem::swap(&mut first, &mut second);
        }
        near = near.max(first);
        far = far.min(second);
        if near > far {
            return false;
        }
    }
    true
}

fn finish_ray_crossings(mut distances: Vec<f32>, ambiguous: bool) -> (usize, bool) {
    distances.sort_by(f32::total_cmp);
    let mut unique = 0;
    let mut previous = f32::NEG_INFINITY;
    for distance in distances {
        if (distance - previous).abs() > 1.0e-5 * (1.0 + distance.abs()) {
            unique += 1;
            previous = distance;
        }
    }
    (unique, ambiguous)
}

#[cfg(test)]
fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(ac);
    closest_point_on_triangle_precomputed(point, a, b, c, ab, ac, normal)
}

fn closest_point_on_triangle_precomputed(
    point: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    ab: Vec3,
    ac: Vec3,
    normal: Vec3,
) -> Vec3 {
    if !normal.is_finite() || normal.length_squared() <= 1.0e-20 {
        return closest_point_on_triangle_edges(point, a, b, c);
    }

    // Ericson's closest-point regions, with a segment fallback for numerical
    // degeneracy.  This also works for open and zero-thickness triangles.
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denominator = d1 - d3;
        if denominator.abs() > EPSILON {
            return a + ab * (d1 / denominator);
        }
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denominator = d2 - d6;
        if denominator.abs() > EPSILON {
            return a + ac * (d2 / denominator);
        }
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        if denominator.abs() > EPSILON {
            return b + (c - b) * ((d4 - d3) / denominator);
        }
    }
    let denominator = va + vb + vc;
    if denominator.abs() > 1.0e-20 {
        let inverse = 1.0 / denominator;
        let v = vb * inverse;
        let w = vc * inverse;
        let result = a + ab * v + ac * w;
        if result.is_finite() {
            return result;
        }
    }
    closest_point_on_triangle_edges(point, a, b, c)
}

fn closest_point_on_triangle_edges(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    [
        closest_point_on_segment(point, a, b),
        closest_point_on_segment(point, b, c),
        closest_point_on_segment(point, c, a),
    ]
    .into_iter()
    .min_by(|left, right| {
        (left - point)
            .length_squared()
            .total_cmp(&(right - point).length_squared())
    })
    .unwrap_or(a)
}

fn closest_point_on_segment(point: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let denominator = ab.length_squared();
    // Only numerically zero edges are degenerate. A fixed 1e-6 threshold here
    // incorrectly collapses small but valid detail triangles in low-poly assets.
    if denominator <= 1.0e-20 || !denominator.is_finite() {
        return a;
    }
    let t = (point - a).dot(ab) / denominator;
    if !t.is_finite() {
        return a;
    }
    a + ab * t.clamp(0.0, 1.0)
}

fn point_in_mesh(point: Vec3, triangle_bvh: &TriangleBvh) -> bool {
    let directions = [
        Vec3::new(1.0, 0.371, 0.173).normalize(),
        Vec3::new(-0.219, 1.0, 0.413).normalize(),
        Vec3::new(0.317, -0.271, 1.0).normalize(),
    ];
    for direction in directions {
        let (count, ambiguous) = triangle_bvh.ray_crossings(point, direction);
        if !ambiguous {
            return count % 2 == 1;
        }
    }
    winding_inside(point, triangle_bvh)
}

fn winding_inside(point: Vec3, triangle_bvh: &TriangleBvh) -> bool {
    let mut angle_sum = 0.0;
    // Iterate in source order, matching the original all-triangle fallback.
    for triangle in &triangle_bvh.triangles {
        let [a, b, c] = triangle.vertices;
        let a = a - point;
        let b = b - point;
        let c = c - point;
        let la = a.length();
        let lb = b.length();
        let lc = c.length();
        if la <= EPSILON || lb <= EPSILON || lc <= EPSILON {
            continue;
        }
        let numerator = a.dot(b.cross(c));
        let denominator = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        angle_sum += numerator.atan2(denominator);
    }
    (angle_sum / (4.0 * std::f32::consts::PI)).abs() > 0.5
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn mat3_finite(matrix: Mat3) -> bool {
    matrix.x_axis.is_finite() && matrix.y_axis.is_finite() && matrix.z_axis.is_finite()
}

/// Extract a proper rotation from a shape-matching covariance. Newton's
/// polar iteration is much less sensitive than independently normalizing
/// covariance columns when a contact makes the covariance nearly singular.
/// The previous valid rotation is retained if no stable fit is available.
fn stable_shape_rotation(matrix: Mat3, fallback: Mat3) -> Mat3 {
    if !mat3_finite(matrix) || !mat3_finite(fallback) {
        return Mat3::IDENTITY;
    }
    let scale = matrix
        .to_cols_array()
        .iter()
        .fold(0.0_f32, |maximum, value| maximum.max(value.abs()));
    if !scale.is_finite() || scale <= EPSILON {
        return fallback;
    }
    let mut polar = matrix / scale;
    let mut stable = true;
    for _ in 0..12 {
        let determinant = polar.determinant();
        if !determinant.is_finite() || determinant.abs() < 1.0e-6 {
            stable = false;
            break;
        }
        let inverse_transpose = polar.inverse().transpose();
        if !mat3_finite(inverse_transpose) {
            stable = false;
            break;
        }
        let next = (polar + inverse_transpose) * 0.5;
        if !mat3_finite(next) {
            stable = false;
            break;
        }
        polar = next;
    }
    if !stable {
        return fallback;
    }

    // Orthonormalize the polar result. If the covariance is rank deficient,
    // retain the last valid rotation rather than inventing a new axis.
    let mut x = polar.x_axis;
    if x.length_squared() <= 1.0e-12 {
        return fallback;
    }
    x = x.normalize();
    let mut y = polar.y_axis - x * x.dot(polar.y_axis);
    if y.length_squared() <= 1.0e-12 {
        return fallback;
    }
    y = y.normalize();
    let z = x.cross(y).normalize();
    let result = Mat3::from_cols(x, y, z);
    if mat3_finite(result) && result.determinant() > 0.0 {
        result
    } else {
        fallback
    }
}

fn solve_tetrahedron(
    particles: &mut [Particle],
    tetrahedron: &TetraConstraint,
    stiffness: f32,
    spacing: f32,
) {
    let indices = tetrahedron.indices;
    let edges = [
        (0, 1, tetrahedron.rest_lengths[0]),
        (0, 2, tetrahedron.rest_lengths[1]),
        (0, 3, tetrahedron.rest_lengths[2]),
        (1, 2, tetrahedron.rest_lengths[3]),
        (1, 3, tetrahedron.rest_lengths[4]),
        (2, 3, tetrahedron.rest_lengths[5]),
    ];
    // A tetrahedron is a vertex block: its six elastic edge projections are
    // visited in a fixed local Gauss--Seidel order.  Unlike the XPBD path this
    // has no accumulated elastic lambda and uses bounded local corrections.
    for (a, b, rest_length) in edges {
        let ia = indices[a];
        let ib = indices[b];
        let delta = particles[ia].position - particles[ib].position;
        let length = delta.length();
        let error = length - rest_length;
        if !error.is_finite() || error.abs() <= spacing * 1.0e-4 {
            continue;
        }
        let normal = if length > EPSILON {
            delta / length
        } else {
            let rest_delta = particles[ia].rest - particles[ib].rest;
            if rest_delta.length_squared() > EPSILON {
                rest_delta.normalize()
            } else {
                continue;
            }
        };
        let inverse_a = particles[ia].inv_mass;
        let inverse_b = particles[ib].inv_mass;
        let inverse_sum = inverse_a + inverse_b;
        if inverse_sum <= EPSILON || !inverse_sum.is_finite() {
            continue;
        }
        let relaxation = stiffness * 0.35;
        let mut correction = -error * relaxation / inverse_sum;
        let maximum = spacing * 0.5 / inverse_sum.max(EPSILON);
        correction = correction.clamp(-maximum, maximum);
        let correction_a = normal * (correction * inverse_a);
        let correction_b = normal * (correction * inverse_b);
        if correction_a.is_finite() && correction_b.is_finite() {
            particles[ia].position += correction_a;
            particles[ib].position -= correction_b;
        }
    }
}

fn solve_distance_constraint(
    particles: &mut [Particle],
    constraint: &mut DistanceConstraint,
    stiffness: f32,
    xpbd: bool,
) {
    if stiffness <= 0.0 || constraint.rest_length <= EPSILON {
        return;
    }
    let a = constraint.a;
    let b = constraint.b;
    let delta = particles[a].position - particles[b].position;
    let length = delta.length();
    let normal = if length > EPSILON {
        delta / length
    } else {
        let rest_delta = particles[a].rest - particles[b].rest;
        if rest_delta.length_squared() > EPSILON {
            rest_delta.normalize()
        } else {
            Vec3::X
        }
    };
    let inverse_a = particles[a].inv_mass;
    let inverse_b = particles[b].inv_mass;
    let inverse_sum = inverse_a + inverse_b;
    if !normal.is_finite() || inverse_sum <= 0.0 || !inverse_sum.is_finite() {
        return;
    }
    let error = length - constraint.rest_length;
    // XPBD compliance is normalized by the local inverse-mass sum.  This makes
    // `stiffness` a useful dimensionless control independent of particle mass
    // units while retaining the XPBD multiplier recurrence.
    let alpha = if xpbd && stiffness < 1.0 {
        inverse_sum * (1.0 / stiffness - 1.0)
    } else {
        0.0
    };
    let denominator = inverse_sum + alpha;
    if !denominator.is_finite() || denominator <= EPSILON {
        return;
    }
    let mut delta_lambda = if xpbd {
        (-error - alpha * constraint.lambda) / denominator
    } else {
        -error * stiffness / inverse_sum
    };
    if !delta_lambda.is_finite() {
        return;
    }
    let maximum_lambda =
        (particles[a].rest - particles[b].rest).length().max(1.0) / inverse_sum.max(EPSILON) * 4.0;
    delta_lambda = delta_lambda.clamp(-maximum_lambda, maximum_lambda);
    if xpbd {
        // Record the multiplier which was actually applied.  Accumulating
        // the unclamped value would make later XPBD iterations diverge from
        // the positional corrections used by the solver.
        constraint.lambda += delta_lambda;
        if !constraint.lambda.is_finite() {
            constraint.lambda = 0.0;
            delta_lambda = 0.0;
        }
    }
    let correction_a = normal * (delta_lambda * inverse_a);
    let correction_b = normal * (delta_lambda * inverse_b);
    if correction_a.is_finite() && correction_b.is_finite() {
        particles[a].position += correction_a;
        particles[b].position -= correction_b;
    }
}

fn solve_cluster(particles: &mut [Particle], cluster: &mut Cluster, stiffness: f32, spacing: f32) {
    if cluster.indices.len() < 2 {
        return;
    }
    // A common translation (including the motionless rest state) already is
    // the desired shape-matching goal. Avoid fitting a singular covariance and
    // accidentally rotating a planar cluster in place.
    let first = cluster.indices[0];
    let translation = particles[first].position - particles[first].rest;
    let tolerance = (spacing * 1.0e-3).max(1.0e-4);
    if cluster.indices.iter().all(|&index| {
        let expected = particles[index].rest + translation;
        (particles[index].position - expected).length_squared() <= tolerance * tolerance
    }) {
        return;
    }
    let mut total_weight = 0.0;
    let mut current_center = Vec3::ZERO;
    for &index in &cluster.indices {
        let weight = particles[index].inv_mass;
        total_weight += weight;
        current_center += particles[index].position * weight;
    }
    if total_weight <= EPSILON || !total_weight.is_finite() {
        return;
    }
    current_center /= total_weight;
    let mut covariance = Mat3::ZERO;
    for &index in &cluster.indices {
        let weight = particles[index].inv_mass;
        let rest_delta = particles[index].rest - cluster.rest_center;
        let current_delta = particles[index].position - current_center;
        covariance += outer(current_delta, rest_delta) * weight;
    }
    if !mat3_finite(covariance) {
        return;
    }
    // Use a normalized covariance for a rigid shape-matching rotation. The
    // full least-squares affine map is intentionally not used here: near
    // singular rest layouts can otherwise produce enormous scale/shear values
    // and an explosive feedback loop during collapse.
    let scale = covariance
        .to_cols_array()
        .iter()
        .fold(0.0_f32, |maximum, value| maximum.max(value.abs()));
    if !scale.is_finite() || scale <= EPSILON {
        return;
    }
    let rotation = if covariance.determinant().abs() <= scale.powi(3) * 1.0e-5 {
        // Polar decomposition alone cannot choose a null-space axis for a
        // planar/line cluster. Recover an exact rigid transform from independent
        // point pairs when possible, which also handles pure rotations.
        let rest_positions = cluster
            .indices
            .iter()
            .map(|&index| particles[index].rest)
            .collect::<Vec<_>>();
        let current_positions = cluster
            .indices
            .iter()
            .map(|&index| particles[index].position)
            .collect::<Vec<_>>();
        if let Some(rotation) =
            rigid_deformation_gradient(&rest_positions, &current_positions, spacing)
        {
            rotation
        } else {
            stable_shape_rotation(covariance / scale, cluster.rotation)
        }
    } else {
        stable_shape_rotation(covariance / scale, cluster.rotation)
    };
    cluster.rotation = rotation;
    let relaxation = stiffness * if cluster.global { 0.12 } else { 0.08 };
    let maximum_correction = spacing * 2.0;
    for &index in &cluster.indices {
        let rest_delta = particles[index].rest - cluster.rest_center;
        let mut target = current_center + rotation * rest_delta;
        if !target.is_finite() {
            target = particles[index].position;
        }
        let mut correction = target - particles[index].position;
        if !correction.is_finite() {
            continue;
        }
        if correction.length_squared() > maximum_correction * maximum_correction {
            correction = correction.normalize() * maximum_correction;
        }
        if particles[index].inv_mass > 0.0 {
            particles[index].position += correction * relaxation;
        }
    }
}

fn build_constraints(
    particles: &[Particle],
    spacing: f32,
) -> (Vec<DistanceConstraint>, Vec<TetraConstraint>, Vec<Cluster>) {
    let rest_positions = particles
        .iter()
        .map(|particle| particle.rest)
        .collect::<Vec<_>>();
    // A two-spacing cell makes all three local radii (1.35, 1.8, and 2.0)
    // require only a 3x3x3 neighborhood in the common case.
    let grid = ParticleGrid::new(&rest_positions, spacing * 2.0);
    let mut distances = Vec::new();
    let radius = spacing * 1.35;
    for a in 0..particles.len() {
        for b in grid.neighbors_within(particles[a].rest, radius) {
            if b <= a {
                continue;
            }
            let length = (particles[a].rest - particles[b].rest).length();
            if length > EPSILON && length <= radius {
                distances.push(DistanceConstraint {
                    a,
                    b,
                    rest_length: length,
                    surface: particles[a].surface || particles[b].surface,
                    lambda: 0.0,
                });
            }
        }
    }
    // Surface constraints are solved first in the XPBD path.  Sorting by the
    // particle indices keeps solver order deterministic despite hash-grid
    // traversal order.
    distances.sort_by(|a, b| {
        b.surface
            .cmp(&a.surface)
            .then_with(|| a.a.cmp(&b.a))
            .then_with(|| a.b.cmp(&b.b))
    });
    let tetrahedra = build_tetrahedra(particles, spacing, &grid);
    let clusters = build_clusters(particles, spacing, &grid);
    (distances, tetrahedra, clusters)
}

fn build_tetrahedra(
    particles: &[Particle],
    spacing: f32,
    grid: &ParticleGrid,
) -> Vec<TetraConstraint> {
    let radius = spacing * 1.8;
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    let maximum_tetrahedra = (particles.len().saturating_mul(16)).min(8_192);
    for center in 0..particles.len() {
        let mut neighbors: Vec<(f32, usize)> = grid
            .neighbors_within(particles[center].rest, radius)
            .into_iter()
            .filter(|index| *index != center)
            .map(|index| {
                (
                    (particles[index].rest - particles[center].rest).length_squared(),
                    index,
                )
            })
            .filter(|(distance, _)| *distance <= radius * radius)
            .collect();
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        neighbors.truncate(6);
        if neighbors.len() < 3 {
            continue;
        }
        for first in 0..neighbors.len() {
            for second in (first + 1)..neighbors.len() {
                for third in (second + 1)..neighbors.len() {
                    let indices = [
                        center,
                        neighbors[first].1,
                        neighbors[second].1,
                        neighbors[third].1,
                    ];
                    let mut key = indices;
                    key.sort_unstable();
                    if !seen.insert(key) || result.len() >= maximum_tetrahedra {
                        continue;
                    }
                    let q = [
                        particles[indices[0]].rest,
                        particles[indices[1]].rest,
                        particles[indices[2]].rest,
                        particles[indices[3]].rest,
                    ];
                    let rest_edges = [q[1] - q[0], q[2] - q[0], q[3] - q[0]];
                    let rest_matrix = Mat3::from_cols(rest_edges[0], rest_edges[1], rest_edges[2]);
                    let determinant = rest_matrix.determinant();
                    if !determinant.is_finite() || determinant.abs() <= 1.0e-8 * spacing.powi(3) {
                        continue;
                    }
                    let rest_lengths = [
                        rest_edges[0].length(),
                        rest_edges[1].length(),
                        rest_edges[2].length(),
                        (rest_edges[1] - rest_edges[0]).length(),
                        (rest_edges[2] - rest_edges[0]).length(),
                        (rest_edges[2] - rest_edges[1]).length(),
                    ];
                    result.push(TetraConstraint {
                        indices,
                        rest_edges,
                        rest_lengths,
                    });
                }
            }
        }
    }
    result
}

fn build_clusters(particles: &[Particle], spacing: f32, grid: &ParticleGrid) -> Vec<Cluster> {
    let mut clusters = Vec::new();
    // Establish the global rigid/affine motion before local clusters refine
    // it.  This is important when a large deformation makes local rest
    // covariances singular.
    if let Some(cluster) = make_cluster(particles, (0..particles.len()).collect(), true) {
        clusters.push(cluster);
    }
    let local_count = particles.len().min(128);
    let stride = (particles.len() / local_count.max(1)).max(1);
    for center in (0..particles.len()).step_by(stride).take(local_count) {
        let radius = spacing * 2.0;
        let mut neighbors: Vec<(f32, usize)> = grid
            .neighbors_within(particles[center].rest, radius)
            .into_iter()
            .map(|index| {
                (
                    (particles[index].rest - particles[center].rest).length_squared(),
                    index,
                )
            })
            .filter(|(distance, _)| *distance <= radius * radius)
            .collect();
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        neighbors.truncate(12);
        if neighbors.len() < 2 {
            continue;
        }
        let indices: Vec<usize> = neighbors.into_iter().map(|(_, index)| index).collect();
        if let Some(cluster) = make_cluster(particles, indices, false) {
            clusters.push(cluster);
        }
    }
    clusters
}

fn make_cluster(particles: &[Particle], indices: Vec<usize>, global: bool) -> Option<Cluster> {
    if indices.len() < 2 {
        return None;
    }
    let mut total_weight = 0.0;
    let mut center = Vec3::ZERO;
    for &index in &indices {
        let weight = particles[index].inv_mass;
        total_weight += weight;
        center += particles[index].rest * weight;
    }
    if total_weight <= EPSILON || !total_weight.is_finite() {
        return None;
    }
    center /= total_weight;
    Some(Cluster {
        indices,
        rest_center: center,
        rotation: Mat3::IDENTITY,
        global,
    })
}

/// Jacobi eigendecomposition of a symmetric 3x3 matrix, followed by a
/// pseudo-inverse.  Small eigenvalues are treated as null directions; this is
/// what lets an exactly planar cluster deform without a volume constraint.
#[allow(clippy::needless_range_loop)]
fn symmetric_pseudo_inverse(matrix: Mat3, spacing: f32) -> Mat3 {
    if !mat3_finite(matrix) {
        return Mat3::ZERO;
    }
    let columns = matrix.to_cols_array_2d();
    let mut a = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            a[row][column] = columns[column][row];
        }
    }
    let mut vectors = [[0.0_f32; 3]; 3];
    for index in 0..3 {
        vectors[index][index] = 1.0;
    }
    for _ in 0..16 {
        let mut p = 0;
        let mut q = 1;
        let mut largest = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > largest {
                largest = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        let diagonal_scale = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
        if largest <= 1.0e-7 * (diagonal_scale + 1.0) {
            break;
        }
        let angle = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let cosine = angle.cos();
        let sine = angle.sin();
        for k in 0..3 {
            if k == p || k == q {
                continue;
            }
            let akp = a[k][p];
            let akq = a[k][q];
            a[k][p] = cosine * akp - sine * akq;
            a[p][k] = a[k][p];
            a[k][q] = sine * akp + cosine * akq;
            a[q][k] = a[k][q];
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
        a[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            let vkp = vectors[k][p];
            let vkq = vectors[k][q];
            vectors[k][p] = cosine * vkp - sine * vkq;
            vectors[k][q] = sine * vkp + cosine * vkq;
        }
    }
    let maximum = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
    if !maximum.is_finite() || maximum <= EPSILON {
        return Mat3::ZERO;
    }
    let tolerance = maximum * 1.0e-5 + spacing * spacing * 1.0e-10;
    let mut inverse = [[0.0_f32; 3]; 3];
    for eigenvector in 0..3 {
        let eigenvalue = a[eigenvector][eigenvector];
        if eigenvalue > tolerance {
            for row in 0..3 {
                for column in 0..3 {
                    inverse[row][column] +=
                        vectors[row][eigenvector] * vectors[column][eigenvector] / eigenvalue;
                }
            }
        }
    }
    Mat3::from_rows(
        Vec3::from_array(inverse[0]),
        Vec3::from_array(inverse[1]),
        Vec3::from_array(inverse[2]),
    )
}

// ---------------------------------------------------------------------------
// Rigid-body point contacts

fn projection_for_motion(start: Vec3, end: Vec3, body: &Body, margin: f32) -> Option<Projection> {
    let rotation = valid_body_transform(body)?;
    let (minimum, maximum) = body.shape.world_aabb(body.position, rotation);
    // A segment outside the collider's expanded world AABB cannot produce a
    // contact. Returning early avoids analytic shape projections for the vast
    // majority of vertices in a dense mesh when only a floor is nearby.
    if !segment_may_touch_aabb(start, end, minimum, maximum, margin) {
        return None;
    }
    // Prefer the first continuous hit when the segment actually crosses a
    // collider. This preserves the entry face for large external deformations;
    // testing only the destination could choose the opposite face after a deep
    // penetration. Resting and already-overlapping points use the discrete
    // projection when no sweep is available.
    let mut separating = false;
    if let Some(projection) = swept_projection(start, end, body, margin, &mut separating) {
        return Some(projection);
    }
    if separating {
        // The sweep explicitly rejected outward motion. Do not let the
        // discrete fallback turn an end still inside the skin into a new
        // contact and cancel the separating velocity.
        return None;
    }
    project_point(end, body, margin)
}

fn segment_may_touch_aabb(
    start: Vec3,
    end: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    margin: f32,
) -> bool {
    let segment_minimum = start.min(end) - Vec3::splat(margin);
    let segment_maximum = start.max(end) + Vec3::splat(margin);
    segment_minimum.x <= maximum.x
        && segment_minimum.y <= maximum.y
        && segment_minimum.z <= maximum.z
        && segment_maximum.x >= minimum.x
        && segment_maximum.y >= minimum.y
        && segment_maximum.z >= minimum.z
}

fn valid_body_transform(body: &Body) -> Option<Quat> {
    if !body.position.is_finite()
        || !body.rotation.is_finite()
        || body.rotation.length_squared() <= EPSILON
    {
        return None;
    }
    body.shape.validate().ok()?;
    Some(body.rotation.normalize())
}

fn project_point(point: Vec3, body: &Body, margin: f32) -> Option<Projection> {
    if !point.is_finite() {
        return None;
    }
    let rotation = valid_body_transform(body)?;
    let inverse_rotation = rotation.conjugate();
    let local = inverse_rotation * (point - body.position);
    let (desired, normal) = match body.shape {
        Shape::Box { half_extents } => project_box_local(local, half_extents, margin)?,
        Shape::Sphere { radius } => project_sphere_local(local, radius, margin)?,
        Shape::Capsule {
            radius,
            half_height,
        } => project_capsule_local(local, radius, half_height, margin)?,
        Shape::Cylinder {
            radius,
            half_height,
        } => project_cylinder_local(local, radius, half_height, margin)?,
    };
    let world_point = body.position + rotation * desired;
    let world_normal = rotation * normal;
    let penetration = (world_point - point).length();
    if world_point.is_finite() && world_normal.is_finite() && penetration.is_finite() {
        Some(Projection {
            point: world_point,
            normal: world_normal,
            penetration,
        })
    } else {
        None
    }
}

fn project_box_local(local: Vec3, half: Vec3, margin: f32) -> Option<(Vec3, Vec3)> {
    let closest = local.clamp(-half, half);
    let delta = local - closest;
    let distance = delta.length();
    if distance > EPSILON {
        if distance > margin {
            return None;
        }
        let normal = delta / distance;
        return Some((closest + normal * margin, normal));
    }
    let mut axis = 0;
    let mut best_distance = f32::INFINITY;
    for candidate in 0..3 {
        let distance = half[candidate] - local[candidate].abs();
        if distance < best_distance {
            best_distance = distance;
            axis = candidate;
        }
    }
    if !best_distance.is_finite() || best_distance < -EPSILON {
        return None;
    }
    let sign = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
    let mut normal = Vec3::ZERO;
    normal[axis] = sign;
    let mut face = local;
    face[axis] = sign * half[axis];
    Some((face + normal * margin, normal))
}

fn project_sphere_local(local: Vec3, radius: f32, margin: f32) -> Option<(Vec3, Vec3)> {
    let distance = local.length();
    let target = radius + margin;
    if distance > target {
        return None;
    }
    let normal = if distance > EPSILON {
        local / distance
    } else {
        Vec3::Y
    };
    Some((normal * target, normal))
}

fn project_capsule_local(
    local: Vec3,
    radius: f32,
    half_height: f32,
    margin: f32,
) -> Option<(Vec3, Vec3)> {
    let closest_y = local.y.clamp(-half_height, half_height);
    let closest = Vec3::new(0.0, closest_y, 0.0);
    let delta = local - closest;
    let distance = delta.length();
    let target = radius + margin;
    if distance > target {
        return None;
    }
    if distance > EPSILON {
        let normal = delta / distance;
        return Some((closest + normal * target, normal));
    }
    // On the capsule axis, choose the nearer side or cap exit.  This avoids a
    // arbitrary sideways push for points near a hemispherical cap.
    let radial = Vec3::new(local.x, 0.0, local.z);
    let radial_length = radial.length();
    let side_exit = radius - radial_length + margin;
    let cap_exit = radius + half_height - local.y.abs() + margin;
    if cap_exit < side_exit {
        let normal = if local.y >= 0.0 { Vec3::Y } else { -Vec3::Y };
        Some((normal * (half_height + radius + margin), normal))
    } else {
        let normal = if radial_length > EPSILON {
            radial / radial_length
        } else {
            Vec3::X
        };
        Some((
            Vec3::new(
                normal.x * (radius + margin),
                local.y,
                normal.z * (radius + margin),
            ),
            normal,
        ))
    }
}

fn project_cylinder_local(
    local: Vec3,
    radius: f32,
    half_height: f32,
    margin: f32,
) -> Option<(Vec3, Vec3)> {
    let radial = Vec3::new(local.x, 0.0, local.z);
    let radial_length = radial.length();
    let outside_radially = radial_length > radius + EPSILON;
    let outside_caps = local.y.abs() > half_height + EPSILON;
    if outside_radially || outside_caps {
        let clamped_radial = if radial_length > EPSILON {
            radial * (radius / radial_length)
        } else {
            Vec3::ZERO
        };
        let closest = Vec3::new(
            clamped_radial.x,
            local.y.clamp(-half_height, half_height),
            clamped_radial.z,
        );
        let delta = local - closest;
        let distance = delta.length();
        if distance > margin {
            return None;
        }
        let normal = if distance > EPSILON {
            delta / distance
        } else if outside_caps {
            if local.y >= 0.0 { Vec3::Y } else { -Vec3::Y }
        } else {
            if radial_length > EPSILON {
                radial / radial_length
            } else {
                Vec3::X
            }
        };
        return Some((closest + normal * margin, normal));
    }

    // Inside the cylinder: exit through the nearest side or cap.
    let side_distance = radius - radial_length;
    let cap_distance = half_height - local.y.abs();
    if side_distance <= cap_distance {
        let normal = if radial_length > EPSILON {
            radial / radial_length
        } else {
            Vec3::X
        };
        let mut desired = Vec3::new(
            normal.x * (radius + margin),
            local.y,
            normal.z * (radius + margin),
        );
        if radial_length <= EPSILON {
            desired.y = local.y;
        }
        Some((desired, normal))
    } else {
        let normal = if local.y >= 0.0 { Vec3::Y } else { -Vec3::Y };
        let mut desired = local;
        desired.y = normal.y * half_height;
        Some((desired + normal * margin, normal))
    }
}

fn body_point_velocity(body: &Body, point: Vec3) -> Vec3 {
    if body.is_static {
        return Vec3::ZERO;
    }
    let linear = if body.linear_velocity.is_finite() {
        body.linear_velocity
    } else {
        Vec3::ZERO
    };
    let angular = if body.angular_velocity.is_finite() {
        body.angular_velocity
    } else {
        Vec3::ZERO
    };
    let velocity = linear + angular.cross(point - body.position);
    if velocity.is_finite() {
        velocity
    } else {
        Vec3::ZERO
    }
}

fn swept_projection(
    start: Vec3,
    end: Vec3,
    body: &Body,
    margin: f32,
    separating: &mut bool,
) -> Option<Projection> {
    *separating = false;
    if !start.is_finite() || !end.is_finite() || (start - end).length_squared() <= 1.0e-14 {
        return None;
    }
    match body.shape {
        Shape::Box { .. } => swept_box_projection(start, end, body, margin, separating),
        Shape::Sphere { .. } => swept_sphere_projection(start, end, body, margin, separating),
        _ => None,
    }
}

fn swept_box_projection(
    start: Vec3,
    end: Vec3,
    body: &Body,
    margin: f32,
    separating: &mut bool,
) -> Option<Projection> {
    let rotation = valid_body_transform(body)?;
    let Shape::Box { half_extents } = body.shape else {
        return None;
    };
    let inverse_rotation = rotation.conjugate();
    let local_start = inverse_rotation * (start - body.position);
    let local_end = inverse_rotation * (end - body.position);
    let expanded = half_extents + Vec3::splat(margin);
    let start_inside_actual = (0..3).all(|axis| local_start[axis].abs() <= half_extents[axis]);
    let start_inside_expanded = (0..3).all(|axis| local_start[axis].abs() <= expanded[axis]);
    // An initially overlapping point is handled by the discrete nearest-face
    // projection.  A point in the skin, however, still needs a sweep: skipping
    // it would allow a large step to tunnel through a thin floor.
    if start_inside_actual {
        return None;
    }
    let direction = local_end - local_start;
    let mut enter = 0.0_f32;
    let mut exit = 1.0_f32;
    let mut normal = Vec3::ZERO;
    for axis in 0..3 {
        if direction[axis].abs() <= 1.0e-8 {
            if local_start[axis].abs() > expanded[axis] {
                return None;
            }
            continue;
        }
        let inverse = 1.0 / direction[axis];
        let mut near = (-expanded[axis] - local_start[axis]) * inverse;
        let mut far = (expanded[axis] - local_start[axis]) * inverse;
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }
        // The entering face is opposite the ray direction, independently of
        // whether the slab intervals had to be swapped.
        let near_normal = if direction[axis] > 0.0 {
            -local_axis(axis)
        } else {
            local_axis(axis)
        };
        if near > enter {
            enter = near;
            normal = near_normal;
        }
        exit = exit.min(far);
        if enter > exit {
            return None;
        }
    }
    if !(0.0..=1.0).contains(&enter) {
        return None;
    }
    let hit = if normal.length_squared() <= EPSILON {
        if !start_inside_expanded {
            return None;
        }
        // The segment starts in the skin. Choose the nearest expanded face,
        // but project the *end* onto that face rather than returning the old
        // start point. The latter cancels tangential sliding and can teleport
        // a particle backwards. Clamping tangential coordinates keeps the hit
        // on the face/edge while preserving as much end motion as possible.
        let mut axis = 0;
        let mut best_distance = f32::INFINITY;
        for candidate in 0..3 {
            let distance = expanded[candidate] - local_start[candidate].abs();
            if distance < best_distance {
                best_distance = distance;
                axis = candidate;
            }
        }
        if !best_distance.is_finite() || best_distance < 0.0 {
            return None;
        }
        let sign = if local_start[axis] >= 0.0 { 1.0 } else { -1.0 };
        normal = local_axis(axis) * sign;
        if direction.dot(normal) > 1.0e-8 {
            // Moving away from the chosen face is separation, not a new
            // contact. Mark it so the discrete fallback cannot recreate a
            // contact while the end is still inside the skin.
            *separating = true;
            return None;
        }
        let mut hit = local_end.clamp(-expanded, expanded);
        hit[axis] = sign * expanded[axis];
        hit
    } else {
        local_start + direction * enter
    };
    let point = body.position + rotation * hit;
    let world_normal = rotation * normal;
    let penetration = (point - end).length();
    if point.is_finite() && world_normal.is_finite() && penetration.is_finite() {
        Some(Projection {
            point,
            normal: world_normal,
            penetration,
        })
    } else {
        None
    }
}

fn swept_sphere_projection(
    start: Vec3,
    end: Vec3,
    body: &Body,
    margin: f32,
    separating: &mut bool,
) -> Option<Projection> {
    let rotation = valid_body_transform(body)?;
    let Shape::Sphere {
        radius: shape_radius,
    } = body.shape
    else {
        return None;
    };
    let inverse_rotation = rotation.conjugate();
    let local_start = inverse_rotation * (start - body.position);
    let local_end = inverse_rotation * (end - body.position);
    let direction = local_end - local_start;
    let target = shape_radius + margin;
    let a = direction.length_squared();
    if a <= EPSILON || local_start.length_squared() <= shape_radius * shape_radius {
        return None;
    }
    let start_distance_squared = local_start.length_squared();
    let c = start_distance_squared - target * target;
    let (hit, normal) = if c <= 0.0 {
        // Start in the skin but outside the actual sphere. Project the end
        // onto the expanded surface instead of returning the old start point;
        // the latter cancels tangential motion. If the end crosses the
        // hemisphere, retain the start-side normal and carry only its
        // tangential displacement so a deep step cannot flip to the far side.
        let start_normal = if start_distance_squared > EPSILON {
            local_start.normalize()
        } else {
            Vec3::Y
        };
        if direction.dot(start_normal) > 1.0e-8 {
            *separating = true;
            return None;
        }
        let end_distance = local_end.length();
        let hit = if end_distance > EPSILON && local_end.dot(start_normal) > 0.0 {
            local_end / end_distance * target
        } else {
            let delta = local_end - local_start;
            let tangent = delta - start_normal * delta.dot(start_normal);
            let candidate = start_normal * target + tangent;
            if candidate.length_squared() > EPSILON && candidate.dot(start_normal) > 0.0 {
                candidate.normalize() * target
            } else {
                start_normal * target
            }
        };
        let normal = if hit.length_squared() > EPSILON {
            hit.normalize()
        } else {
            start_normal
        };
        (hit, normal)
    } else {
        let b = 2.0 * local_start.dot(direction);
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let root = discriminant.sqrt();
        let enter = (-b - root) / (2.0 * a);
        if !(0.0..=1.0).contains(&enter) {
            return None;
        }
        let hit = local_start + direction * enter;
        let normal = if hit.length_squared() > EPSILON {
            hit.normalize()
        } else {
            Vec3::Y
        };
        (hit, normal)
    };
    let point = body.position + rotation * hit;
    let world_normal = rotation * normal;
    let penetration = (point - end).length();
    if point.is_finite() && world_normal.is_finite() && penetration.is_finite() {
        Some(Projection {
            point,
            normal: world_normal,
            penetration,
        })
    } else {
        None
    }
}

fn local_axis(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

fn distribute_vertex_delta(
    particles: &mut [Particle],
    binding: VertexBinding,
    delta: Vec3,
    normal: Vec3,
    variant: DeformationVariant,
    multipliers: &mut [f32],
    multiplier_normals: &mut [Vec3],
) -> [usize; 4] {
    let sum_squares: f32 = binding.active().map(|(_, weight)| weight * weight).sum();
    if sum_squares <= EPSILON {
        return [usize::MAX; 4];
    }
    let mut changed = [usize::MAX; 4];
    let mut changed_count = 0;
    for (index, weight) in binding.active() {
        if index >= particles.len() {
            continue;
        }
        let particle_delta = delta * (weight / sum_squares);
        let old_position = particles[index].position;
        let inverse_mass = particles[index].inv_mass;
        if inverse_mass <= 0.0 {
            continue;
        }
        if variant == DeformationVariant::VbdMesh && inverse_mass > 0.0 {
            let normal_delta = particle_delta.dot(normal);
            if normal_delta > 0.0 {
                let same_normal = multiplier_normals[index].dot(normal) > 0.5;
                let old_lambda = if same_normal {
                    multipliers[index].max(0.0)
                } else {
                    0.0
                };
                let delta_lambda = normal_delta / inverse_mass;
                let new_lambda = (old_lambda + delta_lambda).max(0.0);
                let applied_lambda = (new_lambda - old_lambda).max(0.0);
                particles[index].position = old_position
                    + normal * (applied_lambda * inverse_mass)
                    + (particle_delta - normal * normal_delta);
                multipliers[index] = new_lambda;
                multiplier_normals[index] = normal;
            } else {
                particles[index].position = old_position + particle_delta;
            }
        } else {
            particles[index].position = old_position + particle_delta;
        }
        if !particles[index].position.is_finite() {
            particles[index].position = old_position;
            continue;
        }
        if changed_count < changed.len() {
            changed[changed_count] = index;
            changed_count += 1;
        }
    }
    changed
}

#[cfg(test)]
mod acceleration_tests {
    use super::*;

    fn cube() -> MeshData {
        MeshData {
            vertices: vec![
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
            ],
            triangles: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [3, 7, 6],
                [3, 6, 2],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ],
        }
    }

    fn brute_closest(point: Vec3, mesh: &MeshData) -> (Vec3, f32) {
        let mut best_point = point;
        let mut best_distance = f32::INFINITY;
        for triangle in &mesh.triangles {
            let a = mesh.vertices[triangle[0] as usize];
            let b = mesh.vertices[triangle[1] as usize];
            let c = mesh.vertices[triangle[2] as usize];
            let closest = closest_point_on_triangle(point, a, b, c);
            let distance = (closest - point).length_squared();
            if distance < best_distance {
                best_distance = distance;
                best_point = closest;
            }
        }
        (best_point, best_distance.sqrt())
    }

    fn brute_ray(point: Vec3, mesh: &MeshData, direction: Vec3) -> (usize, bool) {
        let mut distances = Vec::new();
        let mut ambiguous = false;
        for triangle in &mesh.triangles {
            let a = mesh.vertices[triangle[0] as usize];
            let b = mesh.vertices[triangle[1] as usize];
            let c = mesh.vertices[triangle[2] as usize];
            let edge1 = b - a;
            let edge2 = c - a;
            let pvec = direction.cross(edge2);
            let determinant = edge1.dot(pvec);
            if determinant.abs() <= 1.0e-8 {
                continue;
            }
            let inverse = 1.0 / determinant;
            let tvec = point - a;
            let u = tvec.dot(pvec) * inverse;
            let qvec = tvec.cross(edge1);
            let v = direction.dot(qvec) * inverse;
            if u < -1.0e-5 || v < -1.0e-5 || u + v > 1.0 + 1.0e-5 {
                continue;
            }
            if u.abs() <= 1.0e-5 || v.abs() <= 1.0e-5 || (u + v - 1.0).abs() <= 1.0e-5 {
                ambiguous = true;
            }
            let distance = edge2.dot(qvec) * inverse;
            if distance > 1.0e-5 && distance.is_finite() {
                distances.push(distance);
            }
        }
        finish_ray_crossings(distances, ambiguous)
    }

    #[test]
    fn bvh_matches_linear_queries_including_degenerate_triangles() {
        let mut mesh = cube();
        mesh.triangles.push([0, 0, 0]);
        let bvh = TriangleBvh::new(&mesh);
        let directions = [
            Vec3::new(1.0, 0.371, 0.173).normalize(),
            Vec3::new(-0.219, 1.0, 0.413).normalize(),
            Vec3::new(0.317, -0.271, 1.0).normalize(),
            Vec3::X,
        ];
        for index in 0..32 {
            let point = Vec3::new(
                (index as f32 * 0.37).sin() * 2.0,
                (index as f32 * 0.61).cos() * 2.0,
                (index as f32 * 0.43).sin() * 2.0,
            );
            let expected = brute_closest(point, &mesh);
            let actual = bvh.closest_point(point);
            assert!((actual.0 - expected.0).length() < 1.0e-4, "{index}");
            assert!((actual.1 - expected.1).abs() < 1.0e-5, "{index}");
            assert_eq!(actual, bvh.closest_point(point));
            for direction in directions {
                assert_eq!(
                    bvh.ray_crossings(point, direction),
                    brute_ray(point, &mesh, direction)
                );
            }
        }
    }

    #[test]
    fn particle_grid_matches_bounded_linear_queries() {
        let positions = (0..60)
            .map(|index| {
                Vec3::new(
                    (index % 5) as f32 * 0.37,
                    (index / 5 % 4) as f32 * 0.41,
                    (index / 20) as f32 * 0.53,
                )
            })
            .collect::<Vec<_>>();
        let grid = ParticleGrid::new(&positions, 0.5);
        for query in [
            Vec3::ZERO,
            Vec3::new(0.2, 0.3, 0.4),
            Vec3::new(1.1, 0.8, 0.2),
            Vec3::new(-2.0, 3.0, 1.0),
        ] {
            let mut expected = positions
                .iter()
                .enumerate()
                .map(|(index, &position)| ((position - query).length_squared(), index))
                .collect::<Vec<_>>();
            expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            expected.truncate(8);
            let actual = grid.nearest(query, 8);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.1, expected.1);
                assert!((actual.0 - expected.0).abs() < 1.0e-6);
            }
            for radius in [0.1, 0.5, 1.0, 2.0] {
                let mut expected = positions
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &position)| {
                        ((position - query).length_squared() <= radius * radius).then_some(index)
                    })
                    .collect::<Vec<_>>();
                expected.sort_unstable();
                let mut actual = grid.neighbors_within(query, radius);
                actual.sort_unstable();
                assert_eq!(actual, expected, "query={query}, radius={radius}");
            }
        }
    }

    #[test]
    fn skin_sweeps_preserve_tangential_motion() {
        let margin = 1.0e-4;
        let floor = Body::static_body(
            "floor",
            Shape::Box {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            Vec3::new(0.0, -0.5, 0.0),
            Quat::IDENTITY,
        )
        .unwrap();
        let projection = projection_for_motion(
            Vec3::new(0.0, margin, 0.0),
            Vec3::new(1.0, -margin, 0.0),
            &floor,
            margin,
        )
        .expect("floor skin contact");
        assert!((projection.point.x - 1.0).abs() < 1.0e-3);
        assert!((projection.point.y - margin).abs() < 1.0e-3);
        assert!(projection.normal.y > 0.9);
        assert!(
            projection_for_motion(
                Vec3::new(0.0, margin, 0.0),
                Vec3::new(0.0, margin + 0.1, 0.0),
                &floor,
                margin,
            )
            .is_none(),
            "separating box motion generated a contact"
        );
        let skin_margin = 0.001;
        assert!(
            projection_for_motion(
                Vec3::new(0.0, skin_margin * 0.5, 0.0),
                Vec3::new(0.0, skin_margin * 0.75, 0.0),
                &floor,
                skin_margin,
            )
            .is_none(),
            "separating motion inside the box skin generated a contact"
        );

        let sphere = Body::static_body(
            "sphere",
            Shape::Sphere { radius: 1.0 },
            Vec3::ZERO,
            Quat::IDENTITY,
        )
        .unwrap();
        let projection = projection_for_motion(
            Vec3::new(0.0, 1.05, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
            &sphere,
            0.1,
        )
        .expect("sphere skin contact");
        assert!(projection.point.x > 0.5);
        assert!(projection.point.y > 0.0);
        assert!(
            projection_for_motion(
                Vec3::new(0.0, 1.05, 0.0),
                Vec3::new(0.0, 1.2, 0.0),
                &sphere,
                0.1,
            )
            .is_none(),
            "separating sphere motion generated a contact"
        );
        assert!(
            projection_for_motion(
                Vec3::new(0.0, 1.05, 0.0),
                Vec3::new(0.0, 1.075, 0.0),
                &sphere,
                0.1,
            )
            .is_none(),
            "separating motion inside the sphere skin generated a contact"
        );
    }
}
