"""Blender mesh and material helpers for the Racetral vehicle assets.

Coordinates are metres.  Models face +Y in Blender and +Z is up; the glTF
exporter converts this to the usual -Z forward / +Y up convention.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
TEXTURES = ROOT / "assets" / "models" / "textures"
MATERIALS: dict[str, bpy.types.Material] = {}


def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in list(bpy.data.collections):
        if collection.name != "Collection":
            bpy.data.collections.remove(collection)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)
    default = bpy.data.collections.get("Collection")
    if default:
        bpy.data.collections.remove(default)
    MATERIALS.clear()
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 24


def collection(name: str) -> bpy.types.Collection:
    result = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(result)
    return result


def move_to_collection(obj: bpy.types.Object, target: bpy.types.Collection) -> None:
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    target.objects.link(obj)


def empty(
    name: str,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    location: tuple[float, float, float] = (0, 0, 0),
) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    target.objects.link(obj)
    obj.empty_display_type = "PLAIN_AXES"
    obj.empty_display_size = 0.25
    obj.parent = parent
    obj.location = location
    return obj


def _activate(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def box_uv(obj: bpy.types.Object, scale: float = 1.0) -> None:
    """Simple planar UVs; the shared textures are deliberately tileable."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        return
    mesh.update()
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    for polygon in mesh.polygons:
        normal = polygon.normal
        axis = max(range(3), key=lambda i: abs(normal[i]))
        axes = [i for i in range(3) if i != axis]
        for loop_index in polygon.loop_indices:
            co = mesh.vertices[mesh.loops[loop_index].vertex_index].co
            layer.data[loop_index].uv = (co[axes[0]] * scale, co[axes[1]] * scale)


def mesh_object(
    name: str,
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, ...] | list[int]],
    material: bpy.types.Material | None,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    smooth: bool = True,
    uv: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    target.objects.link(obj)
    obj.parent = parent
    if material:
        mesh.materials.append(material)
    for polygon in mesh.polygons:
        polygon.use_smooth = smooth
    if uv:
        box_uv(obj)
    return obj


def bevel(obj: bpy.types.Object, width: float, segments: int = 2) -> bpy.types.Object:
    modifier = obj.modifiers.new("Soft edge highlights", "BEVEL")
    modifier.width = width
    modifier.segments = segments
    modifier.limit_method = "ANGLE"
    modifier.harden_normals = True
    return obj


def weighted_normals(obj: bpy.types.Object) -> None:
    modifier = obj.modifiers.new("Weighted corner normals", "WEIGHTED_NORMAL")
    modifier.keep_sharp = True
    modifier.weight = 40


def box(
    name: str,
    location: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    rotation: tuple[float, float, float] | None = None,
    edge: float = 0.02,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    move_to_collection(obj, target)
    obj.dimensions = dimensions
    _activate(obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.parent = parent
    obj.location = location
    if rotation:
        obj.rotation_euler = rotation
    obj.data.materials.append(material)
    if edge:
        bevel(obj, edge, 3)
        weighted_normals(obj)
    box_uv(obj)
    return obj


def ellipsoid(
    name: str,
    location: tuple[float, float, float],
    scale: tuple[float, float, float],
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    segments: int = 16,
    rings: int = 8,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1, location=location)
    obj = bpy.context.object
    obj.name = name
    move_to_collection(obj, target)
    obj.scale = scale
    _activate(obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.parent = parent
    obj.location = location
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    box_uv(obj)
    return obj


def cylinder(
    name: str,
    location: tuple[float, float, float],
    radius: float,
    depth: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    vertices: int = 16,
    rotation: tuple[float, float, float] | None = None,
    edge: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=location)
    obj = bpy.context.object
    obj.name = name
    move_to_collection(obj, target)
    obj.parent = parent
    obj.location = location
    if rotation:
        obj.rotation_euler = rotation
    obj.data.materials.append(material)
    if edge:
        bevel(obj, edge, 2)
    for polygon in obj.data.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    box_uv(obj)
    return obj


def cone(
    name: str,
    location: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    vertices: int = 16,
    rotation: tuple[float, float, float] | None = None,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices, radius1=radius1, radius2=radius2, depth=depth, location=location
    )
    obj = bpy.context.object
    obj.name = name
    move_to_collection(obj, target)
    obj.parent = parent
    obj.location = location
    if rotation:
        obj.rotation_euler = rotation
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    box_uv(obj)
    return obj


def cylinder_between(
    name: str,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    vertices: int = 12,
) -> bpy.types.Object:
    a, b = Vector(start), Vector(end)
    direction = b - a
    obj = cylinder(
        name,
        tuple((a + b) * 0.5),
        radius,
        direction.length,
        material,
        target,
        parent,
        vertices=vertices,
    )
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(direction.normalized())
    return obj


def torus(
    name: str,
    location: tuple[float, float, float],
    major_radius: float,
    minor_radius: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    rotation: tuple[float, float, float] | None = None,
    major_segments: int = 24,
    minor_segments: int = 8,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_segments=major_segments,
        minor_segments=minor_segments,
        location=location,
        major_radius=major_radius,
        minor_radius=minor_radius,
    )
    obj = bpy.context.object
    obj.name = name
    move_to_collection(obj, target)
    obj.parent = parent
    obj.location = location
    if rotation:
        obj.rotation_euler = rotation
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    box_uv(obj)
    return obj


def tube_path(
    name: str,
    points: list[tuple[float, float, float]],
    radius: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    curved: bool = False,
    resolution: int = 2,
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name + "_curve", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = resolution
    curve.bevel_depth = radius
    curve.bevel_resolution = 1
    curve.resolution_u = resolution
    if curved:
        spline = curve.splines.new("BEZIER")
        spline.bezier_points.add(len(points) - 1)
        for point, co in zip(spline.bezier_points, points):
            point.co = co
            point.handle_left_type = "AUTO"
            point.handle_right_type = "AUTO"
    else:
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for point, co in zip(spline.points, points):
            point.co = (*co, 1)
    obj = bpy.data.objects.new(name, curve)
    target.objects.link(obj)
    obj.parent = parent
    curve.materials.append(material)
    _activate(obj)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.object
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    box_uv(obj)
    return obj


def text_mesh(
    name: str,
    body: str,
    location: tuple[float, float, float],
    size: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    u: tuple[float, float, float] = (1, 0, 0),
    v: tuple[float, float, float] = (0, 1, 0),
    normal: tuple[float, float, float] = (0, 0, 1),
    extrude: float = 0.001,
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name + "_font", "FONT")
    curve.body = body
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    curve.resolution_u = 2
    curve.extrude = extrude
    obj = bpy.data.objects.new(name, curve)
    target.objects.link(obj)
    obj.parent = parent
    obj.location = location
    u_vec, v_vec, n_vec = Vector(u), Vector(v), Vector(normal)
    rotation = Matrix(
        (
            (u_vec.x, v_vec.x, n_vec.x),
            (u_vec.y, v_vec.y, n_vec.y),
            (u_vec.z, v_vec.z, n_vec.z),
        )
    )
    obj.rotation_euler = rotation.to_euler()
    curve.materials.append(material)
    _activate(obj)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.object
    box_uv(obj)
    return obj


def decal_quad(
    name: str,
    center: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    width: float,
    height: float,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    c, u_vec, v_vec = Vector(center), Vector(u), Vector(v)
    verts = [
        tuple(c - u_vec * width * 0.5 - v_vec * height * 0.5),
        tuple(c + u_vec * width * 0.5 - v_vec * height * 0.5),
        tuple(c + u_vec * width * 0.5 + v_vec * height * 0.5),
        tuple(c - u_vec * width * 0.5 + v_vec * height * 0.5),
    ]
    obj = mesh_object(name, verts, [(0, 1, 2, 3)], material, target, parent, smooth=False, uv=False)
    layer = obj.data.uv_layers.new(name="UVMap")
    for loop, uv in zip(obj.data.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        layer.data[loop.index].uv = uv
    return obj


def _image(name: str, filename: str, non_color: bool = False) -> bpy.types.Image:
    image = bpy.data.images.load(str(TEXTURES / filename), check_existing=True)
    image.name = name
    if non_color:
        image.colorspace_settings.name = "Non-Color"
    return image


def textured_material(
    name: str,
    texture: str,
    metallic: float = 0.0,
    normal_strength: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.inputs["Metallic"].default_value = metallic
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    base = nodes.new("ShaderNodeTexImage")
    base.image = _image(name + " base", texture + "_base.png")
    links.new(base.outputs["Color"], shader.inputs["Base Color"])
    rough = nodes.new("ShaderNodeTexImage")
    rough.image = _image(name + " roughness", texture + "_roughness.png", non_color=True)
    links.new(rough.outputs["Color"], shader.inputs["Roughness"])
    if normal_strength > 0:
        normal = nodes.new("ShaderNodeTexImage")
        normal.image = _image(name + " normal", texture + "_normal.png", non_color=True)
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.inputs["Strength"].default_value = normal_strength
        links.new(normal.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    mat.diffuse_color = (0.5, 0.5, 0.5, 1)
    MATERIALS[name] = mat
    return mat


def solid_material(
    name: str,
    color: tuple[float, float, float, float],
    roughness: float = 0.5,
    metallic: float = 0.0,
    alpha: float = 1.0,
    emission: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Alpha"].default_value = alpha
    if emission:
        shader.inputs["Emission Color"].default_value = color
        shader.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = color
    if alpha < 1.0:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "use_transparency_overlap"):
            mat.use_transparency_overlap = False
    MATERIALS[name] = mat
    return mat


def decal_material(name: str, filename: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = 0.55
    image = nodes.new("ShaderNodeTexImage")
    image.image = _image(name + " image", filename)
    links.new(image.outputs["Color"], shader.inputs["Base Color"])
    links.new(image.outputs["Alpha"], shader.inputs["Alpha"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False
    mat.diffuse_color = (0.8, 0.8, 0.7, 1)
    MATERIALS[name] = mat
    return mat


def create_materials() -> dict[str, bpy.types.Material]:
    # Paint keeps its color/roughness textures. High-frequency paint normals
    # sparkle at game scale, so only the other materials use normal maps.
    textured_material("Teal paint", "paint_teal", normal_strength=0.0)
    textured_material("Ivory paint", "paint_ivory", normal_strength=0.0)
    textured_material("Ochre paint", "paint_ochre", normal_strength=0.0)
    textured_material("Red paint", "paint_red", normal_strength=0.0)
    textured_material("Tire rubber", "rubber", normal_strength=1.1)
    textured_material("Brushed metal", "metal", metallic=0.72, normal_strength=0.38)
    textured_material("Dark metal", "dark_metal", metallic=0.58, normal_strength=0.38)
    textured_material("Seat fabric", "fabric", normal_strength=0.85)
    textured_material("Worn leather", "leather", normal_strength=0.85)
    solid_material("Glass", (0.28, 0.40, 0.41, 1), roughness=0.10, alpha=0.24)
    solid_material("Dark glass", (0.08, 0.16, 0.18, 1), roughness=0.16, alpha=0.48)
    solid_material("Black", (0.025, 0.032, 0.031, 1), roughness=0.72)
    solid_material("Warm light", (1.0, 0.76, 0.38, 1), roughness=0.22, emission=1.8)
    solid_material("Red light", (0.65, 0.025, 0.018, 1), roughness=0.25, emission=0.8)
    solid_material("Green light", (0.05, 0.65, 0.20, 1), roughness=0.25, emission=0.8)
    solid_material("Instrument face", (0.12, 0.16, 0.14, 1), roughness=0.42)
    solid_material("Chrome", (0.55, 0.60, 0.57, 1), roughness=0.20, metallic=0.85)
    decal_material("07 decal", "decal_07.png")
    decal_material("12 decal", "decal_12.png")
    decal_material("R-01 decal", "decal_r01.png")
    # Solid-mode viewport colors match the textured materials; rendered
    # materials still use the image nodes above.
    viewport_colors = {
        "Teal paint": (0.04, 0.18, 0.17, 1),
        "Ivory paint": (0.75, 0.70, 0.58, 1),
        "Ochre paint": (0.55, 0.32, 0.08, 1),
        "Red paint": (0.45, 0.08, 0.05, 1),
        "Tire rubber": (0.025, 0.030, 0.028, 1),
        "Brushed metal": (0.25, 0.28, 0.26, 1),
        "Dark metal": (0.04, 0.05, 0.045, 1),
        "Seat fabric": (0.12, 0.09, 0.07, 1),
        "Worn leather": (0.25, 0.12, 0.06, 1),
    }
    for name, color in viewport_colors.items():
        MATERIALS[name].diffuse_color = color
    return MATERIALS


def loft(
    name: str,
    sections: list[dict],
    ring_count: int,
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    open_top: tuple[float, float] | None = None,
    cap_ends: bool = True,
) -> bpy.types.Object:
    """Loft elliptical/superelliptical rings along Y.

    Each section has y, rx, rz, zc and optionally exponent.  The optional
    open_top range removes the upper wall in the cockpit area.
    """
    verts: list[tuple[float, float, float]] = []
    for section in sections:
        exponent = section.get("exponent", 1.0)
        for j in range(ring_count):
            angle = 2 * math.pi * j / ring_count
            c, s = math.cos(angle), math.sin(angle)
            x = section["rx"] * math.copysign(abs(c) ** exponent, c)
            z = section["zc"] + section["rz"] * math.copysign(abs(s) ** exponent, s)
            verts.append((x, section["y"], z))
    faces: list[tuple[int, ...]] = []
    for i in range(len(sections) - 1):
        y_mid = (sections[i]["y"] + sections[i + 1]["y"]) * 0.5
        for j in range(ring_count):
            next_j = (j + 1) % ring_count
            angle = 2 * math.pi * (j + 0.5) / ring_count
            is_top = math.sin(angle) > 0.72
            if open_top and is_top and open_top[0] <= y_mid <= open_top[1]:
                continue
            faces.append((i * ring_count + j, i * ring_count + next_j, (i + 1) * ring_count + next_j, (i + 1) * ring_count + j))
    if cap_ends:
        faces.append(tuple(reversed(range(ring_count))))
        faces.append(tuple((len(sections) - 1) * ring_count + j for j in range(ring_count)))
    return mesh_object(name, verts, faces, material, target, parent, smooth=True, uv=True)


def arch_loft(
    name: str,
    sections: list[dict],
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    glass_material: bpy.types.Material | None = None,
    glass_bands: tuple[int, ...] = (),
    glass_end_bands: tuple[int, ...] = (),
) -> bpy.types.Object:
    """Open-bottom rounded cabin arch lofted along Y.

    Section keys: y, width, base, top.  The arch has nine points from the
    left sill over the roof to the right sill.  Middle longitudinal bands can
    use a transparent material for side windows.
    """
    verts: list[tuple[float, float, float]] = []
    for section in sections:
        w, base, top = section["width"], section["base"], section["top"]
        y = section["y"]
        points = [
            (-w, y, base),
            (-w, y, base + (top - base) * 0.30),
            (-w * 0.91, y, top - (top - base) * 0.06),
            (-w * 0.58, y, top),
            (0, y, top + (top - base) * 0.035),
            (w * 0.58, y, top),
            (w * 0.91, y, top - (top - base) * 0.06),
            (w, y, base + (top - base) * 0.30),
            (w, y, base),
        ]
        verts.extend(points)
    faces: list[tuple[int, ...]] = []
    face_materials: list[int] = []
    for i in range(len(sections) - 1):
        for j in range(8):
            faces.append((i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j + 1, (i + 1) * 9 + j))
            is_side_glass = i in glass_bands and j in (1, 6)
            is_end_glass = i in glass_end_bands and j in (2, 3, 4, 5)
            face_materials.append(1 if (is_side_glass or is_end_glass) and glass_material else 0)
    obj = mesh_object(name, verts, faces, material, target, parent, smooth=True, uv=True)
    if glass_material:
        obj.data.materials.append(glass_material)
        for polygon, index in zip(obj.data.polygons, face_materials):
            polygon.material_index = index
    return obj


def airfoil_wing(
    name: str,
    stations: list[dict],
    material: bpy.types.Material,
    target: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """A continuous tapered wing with an eight-point airfoil section.

    Station keys: x, center_y, chord, z, thickness.
    """
    verts: list[tuple[float, float, float]] = []
    for station in stations:
        x, center, chord, z, thickness = (
            station["x"], station["center_y"], station["chord"], station["z"], station["thickness"]
        )
        profile = [
            (0.50, 0.0),
            (0.31, 0.75),
            (0.00, 1.0),
            (-0.34, 0.42),
            (-0.50, 0.0),
            (-0.34, -0.22),
            (0.00, -0.34),
            (0.31, -0.22),
        ]
        for along, height in profile:
            verts.append((x, center + chord * along, z + thickness * height))
    faces: list[tuple[int, ...]] = []
    for i in range(len(stations) - 1):
        for j in range(8):
            faces.append((i * 8 + j, i * 8 + (j + 1) % 8, (i + 1) * 8 + (j + 1) % 8, (i + 1) * 8 + j))
    faces.append(tuple(reversed(range(8))))
    faces.append(tuple((len(stations) - 1) * 8 + j for j in range(8)))
    return mesh_object(name, verts, faces, material, target, parent, smooth=True, uv=True)


def wheel(
    name: str,
    location: tuple[float, float, float],
    radius: float,
    width: float,
    target: bpy.types.Collection,
    root: bpy.types.Object,
    mats: dict[str, bpy.types.Material],
    tread: bool = True,
    spokes: int = 5,
) -> bpy.types.Object:
    """Build a wheel with its axle along local X and its origin at the hub."""
    hub = empty(name, target, root, location)
    hub["part_role"] = "wheel"
    hub["axle_axis_local"] = "X"
    tread_radius = radius * (0.97 if tread else 1.0)
    profile = [
        (-width * 0.50, radius * 0.70),
        (-width * 0.50, radius * 0.89),
        (-width * 0.40, tread_radius),
        (width * 0.40, tread_radius),
        (width * 0.50, radius * 0.89),
        (width * 0.50, radius * 0.70),
        (width * 0.32, radius * 0.66),
        (-width * 0.32, radius * 0.66),
    ]
    verts: list[tuple[float, float, float]] = []
    segments = 32 if tread else 24
    for j in range(segments):
        angle = 2 * math.pi * j / segments
        # The separate lugs provide the tread silhouette; keeping the base
        # tire at a known radius makes the spawn ground clearance exact.
        tread_wave = 1.0
        for axial, radial in profile:
            r = radial * tread_wave
            verts.append((axial, r * math.cos(angle), r * math.sin(angle)))
    faces: list[tuple[int, ...]] = []
    for j in range(segments):
        next_j = (j + 1) % segments
        for k in range(len(profile)):
            next_k = (k + 1) % len(profile)
            faces.append((j * len(profile) + k, next_j * len(profile) + k, next_j * len(profile) + next_k, j * len(profile) + next_k))
    tire = mesh_object(name + "_tire", verts, faces, mats["Tire rubber"], target, hub, smooth=True, uv=True)
    tire["part_role"] = "soft_tire"
    if tread:
        # Individual lugs are intentionally small; the tire itself remains a
        # continuous quad mesh and can be subdivided independently later.
        for j in range(20):
            angle = 2 * math.pi * j / 20
            lug = box(
                f"{name}_tread_{j:02d}",
                (0, radius * 0.985 * math.cos(angle), radius * 0.985 * math.sin(angle)),
                (width * 0.70, radius * 0.030, radius * 0.16),
                mats["Tire rubber"],
                target,
                hub,
                rotation=(angle, 0, 0),
                edge=radius * 0.018,
            )
            lug["part_role"] = "tire_tread"
    # Rim barrels and hubs are visible from both sides, which is useful when
    # inspecting a vehicle from any angle in the future physics scene.
    for side in (-1, 1):
        x = side * width * 0.51
        cylinder(
            f"{name}_rim_{side}", (x, 0, 0), radius * 0.60, width * 0.055,
            mats["Dark metal"], target, hub, vertices=20, rotation=(0, math.pi / 2, 0), edge=radius * 0.012,
        )
        torus(
            f"{name}_rim_lip_{side}", (x + side * width * 0.035, 0, 0), radius * 0.53, radius * 0.035,
            mats["Chrome"], target, hub, rotation=(0, math.pi / 2, 0), major_segments=24, minor_segments=6,
        )
        cylinder(
            f"{name}_hub_{side}", (x + side * width * 0.045, 0, 0), radius * 0.16, width * 0.09,
            mats["Chrome"], target, hub, vertices=16, rotation=(0, math.pi / 2, 0), edge=radius * 0.01,
        )
        for j in range(spokes):
            angle = 2 * math.pi * j / spokes
            # Spokes lie in the YZ plane and point radially from the hub.
            start = (x + side * width * 0.045, radius * 0.15 * math.cos(angle), radius * 0.15 * math.sin(angle))
            end = (x + side * width * 0.045, radius * 0.49 * math.cos(angle), radius * 0.49 * math.sin(angle))
            cylinder_between(
                f"{name}_spoke_{side}_{j}", start, end, radius * 0.035,
                mats["Chrome"], target, hub, vertices=8,
            )
    return hub


def add_studio(
    target: bpy.types.Collection,
    name: str,
    ortho_scale: float,
    camera_location: tuple[float, float, float] = (6, 8, 5),
    target_point: tuple[float, float, float] = (0, 0, 0.8),
) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new(name + " world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.16, 0.19, 0.20, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
    scene.world = world
    ground_mat = solid_material("Preview ground", (0.20, 0.23, 0.22, 1), roughness=0.82)
    box("Preview ground", (0, 0, -0.055), (200, 200, 0.10), ground_mat, target, edge=0)
    camera_data = bpy.data.cameras.new(name + " camera")
    camera = bpy.data.objects.new(name + " camera", camera_data)
    target.objects.link(camera)
    camera.location = camera_location
    direction = Vector(target_point) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = ortho_scale
    scene.camera = camera
    for label, location, energy, size, color in [
        ("key", (4, 5, 8), 1500, 5.0, (1.0, 0.88, 0.72)),
        ("fill", (-5, 2, 5), 1000, 4.0, (0.65, 0.80, 1.0)),
        ("rim", (0, -5, 6), 1300, 3.0, (1.0, 0.95, 0.82)),
    ]:
        data = bpy.data.lights.new(name + " " + label, "AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        data.color = color
        obj = bpy.data.objects.new(name + " " + label, data)
        target.objects.link(obj)
        obj.location = location
        obj.rotation_euler = (Vector(target_point) - obj.location).to_track_quat("-Z", "Y").to_euler()
    # Eevee's blended alpha is deterministic and matches rasterized glTF
    # materials. Cycles path-traces alpha and produces noisy window glass.
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 64
    scene.render.resolution_x = 900
    scene.render.resolution_y = 650
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"


def export_model(
    target: bpy.types.Collection,
    root: bpy.types.Object,
    blend_path: Path,
    glb_path: Path,
) -> None:
    """Save a clean source file and export only the asset collection."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in target.all_objects:
        if obj.type == "MESH":
            obj.data.name = obj.name + "_mesh"
        obj.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
        export_animations=False,
        export_extras=True,
    )


def render_preview(path: Path) -> None:
    scene = bpy.context.scene
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
