use glam::Vec3;

use crate::{Body, BodyId, Shape};

const EPSILON: f32 = 1.0e-6;
const CONTACT_EPSILON: f32 = 1.0e-4;

#[derive(Clone, Copy, Debug)]
struct RawContact {
    /// Unit normal in the direction supplied by the collision routine.
    normal: Vec3,
    point: Vec3,
    penetration: f32,
}

impl RawContact {
    fn new(normal: Vec3, point: Vec3, penetration: f32) -> Option<Self> {
        if normal.length_squared() <= EPSILON
            || !normal.is_finite()
            || !point.is_finite()
            || !penetration.is_finite()
        {
            return None;
        }
        Some(Self {
            normal: normal.normalize(),
            point,
            penetration: penetration.max(0.0),
        })
    }

    fn flipped(mut self) -> Self {
        self.normal = -self.normal;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Contact {
    pub body_a: BodyId,
    pub body_b: BodyId,
    /// Unit normal pointing from body A toward body B.
    pub normal: Vec3,
    pub point: Vec3,
    pub penetration: f32,
    pub friction: f32,
    pub restitution: f32,
    pub initial_normal_velocity: f32,
    pub normal_impulse: f32,
    pub tangent_impulse: Vec3,
}

impl Contact {
    fn new(a: &Body, b: &Body, raw: RawContact) -> Option<Self> {
        Some(Self {
            body_a: a.id,
            body_b: b.id,
            normal: raw.normal,
            point: raw.point,
            penetration: raw.penetration,
            friction: (a.friction * b.friction).sqrt(),
            restitution: a.restitution.max(b.restitution),
            initial_normal_velocity: 0.0,
            normal_impulse: 0.0,
            tangent_impulse: Vec3::ZERO,
        })
    }
}

pub(crate) fn detect(a: &Body, b: &Body) -> Vec<Contact> {
    match (a.shape, b.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            sphere_sphere(a.position, ra, b.position, rb)
                .and_then(|raw| Contact::new(a, b, raw))
                .into_iter()
                .collect()
        }
        (Shape::Sphere { radius }, Shape::Box { .. }) => sphere_box(a.position, radius, b)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Box { .. }, Shape::Sphere { radius }) => sphere_box(b.position, radius, a)
            .map(RawContact::flipped)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Box { .. }, Shape::Box { .. }) => box_box(a, b),
        (Shape::Sphere { radius }, Shape::Capsule { .. }) => sphere_capsule(a.position, radius, b)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Capsule { .. }, Shape::Sphere { radius }) => sphere_capsule(b.position, radius, a)
            .map(RawContact::flipped)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Capsule { .. }, Shape::Capsule { .. }) => capsule_capsule(a, b),
        (Shape::Capsule { .. }, Shape::Box { .. }) => capsule_box(a, b)
            .into_iter()
            .filter_map(|raw| Contact::new(a, b, raw))
            .collect(),
        (Shape::Box { .. }, Shape::Capsule { .. }) => capsule_box(b, a)
            .into_iter()
            .map(RawContact::flipped)
            .filter_map(|raw| Contact::new(a, b, raw))
            .collect(),
        (Shape::Cylinder { .. }, Shape::Box { .. }) => cylinder_box(a, b)
            .into_iter()
            .filter_map(|raw| Contact::new(a, b, raw))
            .collect(),
        (Shape::Box { .. }, Shape::Cylinder { .. }) => cylinder_box(b, a)
            .into_iter()
            .map(RawContact::flipped)
            .filter_map(|raw| Contact::new(a, b, raw))
            .collect(),
        (Shape::Sphere { radius }, Shape::Cylinder { .. }) => sphere_capsule(a.position, radius, b)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Cylinder { .. }, Shape::Sphere { radius }) => sphere_capsule(b.position, radius, a)
            .map(RawContact::flipped)
            .and_then(|raw| Contact::new(a, b, raw))
            .into_iter()
            .collect(),
        (Shape::Capsule { .. }, Shape::Cylinder { .. })
        | (Shape::Cylinder { .. }, Shape::Capsule { .. })
        | (Shape::Cylinder { .. }, Shape::Cylinder { .. }) => capsule_capsule(a, b),
    }
}

fn sphere_sphere(a: Vec3, ra: f32, b: Vec3, rb: f32) -> Option<RawContact> {
    let delta = b - a;
    let distance = delta.length();
    let normal = if distance > EPSILON {
        delta / distance
    } else {
        Vec3::X
    };
    let penetration = ra + rb - distance;
    if penetration < -CONTACT_EPSILON {
        return None;
    }
    let point = (a + normal * ra + b - normal * rb) * 0.5;
    RawContact::new(normal, point, penetration)
}

/// Contact normal points from the sphere toward the box.
fn sphere_box(sphere_center: Vec3, radius: f32, box_body: &Body) -> Option<RawContact> {
    let Shape::Box { half_extents } = box_body.shape else {
        return None;
    };
    let local_center = box_body.rotation.conjugate() * (sphere_center - box_body.position);
    let closest_local = local_center.clamp(-half_extents, half_extents);
    let closest_world = box_body.position + box_body.rotation * closest_local;
    let delta = closest_world - sphere_center;
    let distance = delta.length();
    let outside = (local_center - closest_local).length_squared() > 1.0e-12;

    if outside && distance > EPSILON {
        let penetration = radius - distance;
        if penetration < -CONTACT_EPSILON {
            return None;
        }
        let normal = delta / distance;
        let sphere_surface = sphere_center + normal * radius;
        let point = (sphere_surface + closest_world) * 0.5;
        return RawContact::new(normal, point, penetration);
    }

    // The sphere center is inside (or exactly on) the box. Choose the nearest
    // face so the contact normal points along the shortest exit direction.
    let mut best_axis = 0;
    let mut best_distance = f32::INFINITY;
    for axis in 0..3 {
        let distance_to_face = half_extents[axis] - local_center[axis].abs();
        if distance_to_face < best_distance {
            best_distance = distance_to_face;
            best_axis = axis;
        }
    }
    let face_sign = if local_center[best_axis] >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let mut face_local = local_center;
    face_local[best_axis] = face_sign * half_extents[best_axis];
    let face_world = box_body.position + box_body.rotation * face_local;
    let exit_direction = box_body.rotation * local_axis(best_axis) * face_sign;
    let normal = -exit_direction;
    let penetration = radius + best_distance.max(0.0);
    let sphere_surface = sphere_center + normal * radius;
    let point = (sphere_surface + face_world) * 0.5;
    RawContact::new(normal, point, penetration)
}

/// Central segment for capsule-style curved contacts. Cylinders use the same
/// segment as an approximation for pairs other than cylinder/box.
fn capsule_segment(body: &Body) -> (Vec3, Vec3) {
    let half_height = match body.shape {
        Shape::Capsule { half_height, .. } | Shape::Cylinder { half_height, .. } => half_height,
        _ => return (body.position, body.position),
    };
    let axis = body.rotation * Vec3::Y * half_height;
    (body.position - axis, body.position + axis)
}

fn curved_radius(body: &Body) -> Option<f32> {
    match body.shape {
        Shape::Capsule { radius, .. } | Shape::Cylinder { radius, .. } => Some(radius),
        _ => None,
    }
}

fn closest_point_on_segment(point: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let denominator = ab.length_squared();
    if denominator <= EPSILON {
        return a;
    }
    a + ab * ((point - a).dot(ab) / denominator).clamp(0.0, 1.0)
}

/// Contact normal points from the sphere toward the capsule.
fn sphere_capsule(sphere_center: Vec3, sphere_radius: f32, capsule: &Body) -> Option<RawContact> {
    let radius = curved_radius(capsule)?;
    let (a, b) = capsule_segment(capsule);
    let closest = closest_point_on_segment(sphere_center, a, b);
    let delta = closest - sphere_center;
    let distance = delta.length();
    let normal = if distance > EPSILON {
        delta / distance
    } else {
        let from_capsule = sphere_center - capsule.position;
        if from_capsule.length_squared() > EPSILON {
            -from_capsule.normalize()
        } else {
            let axis = capsule.rotation * Vec3::Y;
            let perpendicular = axis.cross(Vec3::X);
            if perpendicular.length_squared() > EPSILON {
                -perpendicular.normalize()
            } else {
                -axis.cross(Vec3::Z).normalize()
            }
        }
    };
    let penetration = sphere_radius + radius - distance;
    if penetration < -CONTACT_EPSILON {
        return None;
    }
    let sphere_surface = sphere_center + normal * sphere_radius;
    let capsule_surface = closest - normal * radius;
    let point = (sphere_surface + capsule_surface) * 0.5;
    RawContact::new(normal, point, penetration)
}

fn closest_segments(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> (Vec3, Vec3) {
    let d1 = b - a;
    let d2 = d - c;
    let r = a - c;
    let aa = d1.length_squared();
    let ee = d2.length_squared();
    let ff = d2.dot(r);
    let s;
    let t;

    if aa <= EPSILON && ee <= EPSILON {
        return (a, c);
    }
    if aa <= EPSILON {
        s = 0.0;
        t = (ff / ee).clamp(0.0, 1.0);
    } else {
        let cc = d1.dot(r);
        if ee <= EPSILON {
            t = 0.0;
            s = (-cc / aa).clamp(0.0, 1.0);
        } else {
            let bb = d1.dot(d2);
            let denominator = aa * ee - bb * bb;
            if denominator.abs() > EPSILON {
                s = ((bb * ff - cc * ee) / denominator).clamp(0.0, 1.0);
            } else {
                s = 0.0;
            }
            let mut t_value = (bb * s + ff) / ee;
            let mut s_value = s;
            if t_value < 0.0 {
                t_value = 0.0;
                s_value = (-cc / aa).clamp(0.0, 1.0);
            } else if t_value > 1.0 {
                t_value = 1.0;
                s_value = ((bb - cc) / aa).clamp(0.0, 1.0);
            }
            return (a + d1 * s_value, c + d2 * t_value);
        }
    }
    (a + d1 * s, c + d2 * t)
}

fn capsule_capsule(a: &Body, b: &Body) -> Vec<Contact> {
    let (Some(ra), Some(rb)) = (curved_radius(a), curved_radius(b)) else {
        return Vec::new();
    };
    let (a0, a1) = capsule_segment(a);
    let (b0, b1) = capsule_segment(b);
    let (point_a, point_b) = closest_segments(a0, a1, b0, b1);
    let delta = point_b - point_a;
    let distance = delta.length();
    let normal = if distance > EPSILON {
        delta / distance
    } else {
        let center_delta = b.position - a.position;
        if center_delta.length_squared() > EPSILON {
            center_delta.normalize()
        } else {
            Vec3::X
        }
    };
    let penetration = ra + rb - distance;
    if penetration < -CONTACT_EPSILON {
        return Vec::new();
    }
    let surface_a = point_a + normal * ra;
    let surface_b = point_b - normal * rb;
    RawContact::new(normal, (surface_a + surface_b) * 0.5, penetration)
        .and_then(|raw| Contact::new(a, b, raw))
        .into_iter()
        .collect()
}

/// A capsule/box pair is tested as a closely spaced union of spheres along the
/// capsule segment. Spacing is at most half a radius (up to the sample cap),
/// giving stable support on flat surfaces without a physics dependency.
fn capsule_box(capsule: &Body, box_body: &Body) -> Vec<RawContact> {
    let Shape::Capsule {
        radius,
        half_height: _,
    } = capsule.shape
    else {
        return Vec::new();
    };
    let (a, b) = capsule_segment(capsule);
    let length = (b - a).length();
    let samples = ((length / (radius * 0.5)).ceil() as usize + 1).clamp(2, 17);
    let mut result: Vec<RawContact> = Vec::new();
    for index in 0..samples {
        let t = index as f32 / (samples - 1) as f32;
        let center = a.lerp(b, t);
        let Some(contact) = sphere_box(center, radius, box_body) else {
            continue;
        };
        if !result.iter().any(|existing| {
            (existing.point - contact.point).length_squared() < 1.0e-8
                && (existing.normal - contact.normal).length_squared() < 1.0e-8
        }) {
            result.push(contact);
        }
    }
    result
}

#[derive(Clone, Copy)]
enum AxisSource {
    A(usize),
    B(usize),
    Cross,
}

#[derive(Clone, Copy)]
struct SatAxis {
    normal: Vec3,
    overlap: f32,
    source: AxisSource,
}

fn box_axes(body: &Body) -> [Vec3; 3] {
    let rotation = glam::Mat3::from_quat(body.rotation);
    [rotation.x_axis, rotation.y_axis, rotation.z_axis]
}

fn box_half_extents(body: &Body) -> Vec3 {
    match body.shape {
        Shape::Box { half_extents } => half_extents,
        _ => Vec3::ZERO,
    }
}

fn projection_radius(axes: [Vec3; 3], half: Vec3, normal: Vec3) -> f32 {
    (0..3)
        .map(|index| half[index] * axes[index].dot(normal).abs())
        .sum()
}

fn box_box(a: &Body, b: &Body) -> Vec<Contact> {
    let a_axes = box_axes(a);
    let b_axes = box_axes(b);
    let a_half = box_half_extents(a);
    let b_half = box_half_extents(b);
    let delta = b.position - a.position;
    let mut best: Option<SatAxis> = None;

    let mut consider = |normal: Vec3, source: AxisSource| -> bool {
        if normal.length_squared() <= EPSILON {
            return true;
        }
        let mut normal = normal.normalize();
        if normal.dot(delta) < 0.0 {
            normal = -normal;
        }
        let distance = normal.dot(delta);
        let overlap = projection_radius(a_axes, a_half, normal)
            + projection_radius(b_axes, b_half, normal)
            - distance;
        if overlap < -CONTACT_EPSILON {
            return false;
        }
        // Prefer face axes over edge cross products when they are nearly
        // equivalent; this avoids unstable edge normals for resting boxes.
        let score = overlap
            + match source {
                AxisSource::Cross => 0.002,
                _ => 0.0,
            };
        let replace = best.is_none_or(|current| {
            score + 1.0e-5
                < current.overlap
                    + match current.source {
                        AxisSource::Cross => 0.002,
                        _ => 0.0,
                    }
        });
        if replace {
            best = Some(SatAxis {
                normal,
                overlap,
                source,
            });
        }
        true
    };

    for (index, axis) in a_axes.iter().enumerate() {
        if !consider(*axis, AxisSource::A(index)) {
            return Vec::new();
        }
    }
    for (index, axis) in b_axes.iter().enumerate() {
        if !consider(*axis, AxisSource::B(index)) {
            return Vec::new();
        }
    }
    for a_axis in a_axes {
        for b_axis in b_axes {
            if !consider(a_axis.cross(b_axis), AxisSource::Cross) {
                return Vec::new();
            }
        }
    }

    let Some(best) = best else {
        return Vec::new();
    };
    match best.source {
        AxisSource::Cross => {
            let point_a = support_point(a, best.normal);
            let point_b = support_point(b, -best.normal);
            RawContact::new(best.normal, (point_a + point_b) * 0.5, best.overlap)
                .and_then(|raw| Contact::new(a, b, raw))
                .into_iter()
                .collect()
        }
        AxisSource::A(index) => face_contacts(a, b, index, best),
        AxisSource::B(index) => face_contacts(a, b, index, best),
    }
}

fn support_point(body: &Body, direction: Vec3) -> Vec3 {
    let half = box_half_extents(body);
    let local_direction = body.rotation.conjugate() * direction;
    let local = Vec3::new(
        if local_direction.x >= 0.0 {
            half.x
        } else {
            -half.x
        },
        if local_direction.y >= 0.0 {
            half.y
        } else {
            -half.y
        },
        if local_direction.z >= 0.0 {
            half.z
        } else {
            -half.z
        },
    );
    body.position + body.rotation * local
}

#[derive(Clone, Copy)]
struct Face {
    center: Vec3,
    normal: Vec3,
    u: Vec3,
    v: Vec3,
    hu: f32,
    hv: f32,
    vertices: [Vec3; 4],
}

fn local_axis(index: usize) -> Vec3 {
    match index {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

fn make_face(body: &Body, axis: usize, sign: f32) -> Face {
    let half = box_half_extents(body);
    let axis_vector = local_axis(axis);
    let normal = body.rotation * axis_vector * sign;
    let center = body.position + body.rotation * (axis_vector * sign * half[axis]);
    let u_index = (axis + 1) % 3;
    let v_index = (axis + 2) % 3;
    let u = body.rotation * local_axis(u_index);
    let v = body.rotation * local_axis(v_index);
    let hu = half[u_index];
    let hv = half[v_index];
    let vertices = [
        center - u * hu - v * hv,
        center + u * hu - v * hv,
        center + u * hu + v * hv,
        center - u * hu + v * hv,
    ];
    Face {
        center,
        normal,
        u,
        v,
        hu,
        hv,
        vertices,
    }
}

fn incident_face(body: &Body, reference_normal: Vec3) -> Face {
    let mut best = make_face(body, 0, 1.0);
    let mut best_alignment = f32::NEG_INFINITY;
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let face = make_face(body, axis, sign);
            let alignment = face.normal.dot(-reference_normal);
            if alignment > best_alignment {
                best = face;
                best_alignment = alignment;
            }
        }
    }
    best
}

fn clip_polygon(polygon: &[Vec3], plane_point: Vec3, plane_normal: Vec3) -> Vec<Vec3> {
    if polygon.is_empty() {
        return Vec::new();
    }
    let mut output = Vec::new();
    let distance = |point: Vec3| (point - plane_point).dot(plane_normal);
    let mut previous = polygon[polygon.len() - 1];
    let mut previous_distance = distance(previous);
    let mut previous_inside = previous_distance <= CONTACT_EPSILON;
    for &current in polygon {
        let current_distance = distance(current);
        let current_inside = current_distance <= CONTACT_EPSILON;
        if current_inside != previous_inside {
            let denominator = previous_distance - current_distance;
            if denominator.abs() > EPSILON {
                let t = previous_distance / denominator;
                output.push(previous.lerp(current, t));
            }
        }
        if current_inside {
            output.push(current);
        }
        previous = current;
        previous_distance = current_distance;
        previous_inside = current_inside;
    }
    output
}

/// Find the box face whose support feature is closest to the cylinder. For a
/// flat floor this produces a line manifold along the cylinder side or a disk
/// manifold on its cap, rather than a single rounded-capsule contact.
fn cylinder_box(cylinder: &Body, box_body: &Body) -> Vec<RawContact> {
    let Shape::Cylinder { .. } = cylinder.shape else {
        return Vec::new();
    };
    let Shape::Box { half_extents } = box_body.shape else {
        return Vec::new();
    };
    let mut best: Option<(f32, Vec<RawContact>)> = None;
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let face = make_face(box_body, axis, sign);
            let Some((depth, contacts)) =
                cylinder_face_contacts(cylinder, &face, half_extents[axis])
            else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|(best_depth, _)| depth < *best_depth - 1.0e-6)
            {
                best = Some((depth, contacts));
            }
        }
    }
    best.map(|(_, contacts)| contacts).unwrap_or_default()
}

fn cylinder_face_contacts(
    cylinder: &Body,
    face: &Face,
    box_face_half_extent: f32,
) -> Option<(f32, Vec<RawContact>)> {
    let Shape::Cylinder {
        radius,
        half_height,
    } = cylinder.shape
    else {
        return None;
    };
    let axis = cylinder.rotation * Vec3::Y;
    let toward_box = -face.normal;
    let along = axis.dot(toward_box);
    let perpendicular = toward_box - axis * along;

    // Support in the direction from the box toward the cylinder's contact
    // feature. Side contacts use a rim segment; cap contacts use a sampled
    // disk when the axis is normal to the face.
    let mut feature = if perpendicular.length_squared() <= 1.0e-12 {
        let cap_center = cylinder.position + axis * (half_height * along.signum());
        let helper = if axis.abs().dot(Vec3::Z) < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let u = axis.cross(helper).normalize();
        let v = axis.cross(u).normalize();
        (0..16)
            .map(|index| {
                let angle = index as f32 * std::f32::consts::TAU / 16.0;
                cap_center + (u * angle.cos() + v * angle.sin()) * radius
            })
            .collect::<Vec<_>>()
    } else {
        let radial = perpendicular.normalize() * radius;
        // Keep both rim endpoints even for a slightly tilted cylinder. Their
        // individual depths decide which end is actually touching. Switching
        // to one support point at an epsilon tilt creates an artificial
        // rocking mode from floating-point drift.
        vec![
            cylinder.position - axis * half_height + radial,
            cylinder.position + axis * half_height + radial,
        ]
    };

    feature = clip_to_face(feature, face);
    if feature.is_empty() {
        return None;
    }

    let mut contacts = Vec::new();
    let mut closest_depth = f32::INFINITY;
    for point in feature {
        let depth = (face.center - point).dot(face.normal);
        // A support point beyond the opposite box face is not a contact with
        // this face; it may belong to another face or be a missed edge case.
        if depth < -CONTACT_EPSILON || depth > 2.0 * box_face_half_extent + CONTACT_EPSILON {
            continue;
        }
        closest_depth = closest_depth.min(depth);
        let contact_point = point + face.normal * (depth.max(0.0) * 0.5);
        if let Some(raw) = RawContact::new(-face.normal, contact_point, depth.max(0.0))
            && !contacts
                .iter()
                .any(|existing: &RawContact| (existing.point - raw.point).length_squared() < 1.0e-8)
        {
            contacts.push(raw);
        }
    }
    if contacts.is_empty() || !closest_depth.is_finite() {
        None
    } else {
        Some((closest_depth, contacts))
    }
}

fn clip_to_face(mut polygon: Vec<Vec3>, face: &Face) -> Vec<Vec3> {
    for (tangent, half) in [(face.u, face.hu), (face.v, face.hv)] {
        for sign in [-1.0, 1.0] {
            let side_normal = tangent * sign;
            let plane_point = face.center + side_normal * half;
            polygon = clip_polygon(&polygon, plane_point, side_normal);
            if polygon.is_empty() {
                return polygon;
            }
        }
    }
    polygon
}

/// Build a manifold for a face axis. `reference_axis` describes the face on
/// whichever box supplied the SAT axis; the returned contacts are always
/// ordered as the original A/B pair.
fn face_contacts(a: &Body, b: &Body, reference_axis: usize, best: SatAxis) -> Vec<Contact> {
    let source_is_a = matches!(best.source, AxisSource::A(_));
    let (reference, incident) = if source_is_a { (a, b) } else { (b, a) };
    let reference_axis_vector = box_axes(reference)[reference_axis];
    let outward = if source_is_a {
        best.normal
    } else {
        -best.normal
    };
    let reference_sign = if outward.dot(reference_axis_vector) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let reference_face = make_face(reference, reference_axis, reference_sign);
    let incident_face = incident_face(incident, reference_face.normal);
    let mut polygon = incident_face.vertices.to_vec();

    for (tangent, half) in [
        (reference_face.u, reference_face.hu),
        (reference_face.v, reference_face.hv),
    ] {
        for sign in [-1.0, 1.0] {
            let side_normal = tangent * sign;
            let plane_point = reference_face.center + side_normal * half;
            polygon = clip_polygon(&polygon, plane_point, side_normal);
            if polygon.is_empty() {
                break;
            }
        }
        if polygon.is_empty() {
            break;
        }
    }

    let mut result = Vec::new();
    for point in polygon {
        let depth = (reference_face.center - point).dot(reference_face.normal);
        if depth < -CONTACT_EPSILON {
            continue;
        }
        let contact_point = point + reference_face.normal * (depth.max(0.0) * 0.5);
        if let Some(contact) = RawContact::new(best.normal, contact_point, depth)
            .and_then(|raw| Contact::new(a, b, raw))
            && !result.iter().any(|existing: &Contact| {
                (existing.point - contact.point).length_squared() < 1.0e-8
            })
        {
            result.push(contact);
        }
    }

    if result.is_empty() {
        let point_a = support_point(a, best.normal);
        let point_b = support_point(b, -best.normal);
        if let Some(contact) = RawContact::new(best.normal, (point_a + point_b) * 0.5, best.overlap)
            .and_then(|raw| Contact::new(a, b, raw))
        {
            result.push(contact);
        }
    }
    // Clipping starts at different vertices when the reference body changes.
    // Canonicalize the order so sequential impulses do not depend on pair
    // ordering or floating-point tie-breaking in polygon construction.
    result.sort_by(|a, b| {
        a.point
            .x
            .total_cmp(&b.point.x)
            .then_with(|| a.point.y.total_cmp(&b.point.y))
            .then_with(|| a.point.z.total_cmp(&b.point.z))
    });
    result
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;

    fn body(id: u64, shape: Shape, position: Vec3) -> Body {
        let mut body =
            Body::new(format!("body-{id}"), shape, position, Quat::IDENTITY, 1.0).unwrap();
        body.id = BodyId(id);
        body
    }

    #[test]
    fn sphere_sphere_has_consistent_normal_and_penetration() {
        let a = body(1, Shape::Sphere { radius: 1.0 }, Vec3::ZERO);
        let b = body(2, Shape::Sphere { radius: 1.0 }, Vec3::new(1.5, 0.0, 0.0));
        let contacts = detect(&a, &b);
        assert_eq!(contacts.len(), 1);
        assert!((contacts[0].normal - Vec3::X).length() < 1.0e-5);
        assert!((contacts[0].penetration - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn box_face_manifold_is_independent_of_pair_order() {
        let floor = body(
            1,
            Shape::Box {
                half_extents: Vec3::new(5.0, 0.5, 5.0),
            },
            Vec3::new(0.0, -0.5, 0.0),
        );
        let cube = body(
            2,
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            Vec3::new(0.0, 0.5, 0.0),
        );
        let forward = detect(&floor, &cube);
        let reverse = detect(&cube, &floor);
        assert!(!forward.is_empty());
        assert_eq!(forward.len(), reverse.len());
        assert!(
            forward
                .iter()
                .all(|contact| contact.normal.dot(Vec3::Y) > 0.99)
        );
        assert!(
            reverse
                .iter()
                .all(|contact| contact.normal.dot(Vec3::Y) < -0.99)
        );
        for (a, b) in forward.iter().zip(reverse.iter()) {
            assert!((a.penetration - b.penetration).abs() < 1.0e-5);
            assert!((a.point - b.point).length() < 1.0e-5);
        }
    }

    #[test]
    fn rotated_box_manifold_is_independent_of_pair_order() {
        let mut a = body(
            1,
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            Vec3::ZERO,
        );
        a.rotation = Quat::from_rotation_z(0.4);
        let mut b = body(
            2,
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            Vec3::new(0.8, 0.1, 0.2),
        );
        b.rotation = Quat::from_rotation_y(0.3);
        let forward = detect(&a, &b);
        let reverse = detect(&b, &a);
        assert_eq!(forward.len(), reverse.len());
        assert!(!forward.is_empty());
        for (a, b) in forward.iter().zip(reverse.iter()) {
            assert!((a.normal + b.normal).length() < 1.0e-5);
            assert!((a.point - b.point).length() < 1.0e-5);
            assert!((a.penetration - b.penetration).abs() < 1.0e-5);
        }
    }

    #[test]
    fn box_face_produces_four_contacts() {
        let floor = body(
            1,
            Shape::Box {
                half_extents: Vec3::new(5.0, 0.5, 5.0),
            },
            Vec3::new(0.0, -0.5, 0.0),
        );
        let cube = body(
            2,
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            Vec3::new(0.0, 0.5, 0.0),
        );
        let contacts = detect(&floor, &cube);
        assert!(contacts.len() >= 4, "got {} contacts", contacts.len());
        assert!(
            contacts
                .iter()
                .all(|contact| contact.normal.dot(Vec3::Y) > 0.99)
        );
    }
}
