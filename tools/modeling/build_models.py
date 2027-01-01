#!/usr/bin/env python3
"""Build the three Racetral vehicle models in Blender.

Usage:
    python3 tools/modeling/generate_textures.py
    blender -b --factory-startup --python tools/modeling/build_models.py

The script writes editable .blend files, self-contained GLB files, and preview
renders under assets/models. It deliberately does not add game logic.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy

# Some distro Blender builds use a Conda Python but omit its site-packages
# from sys.path.  The glTF exporter needs NumPy; use that existing install
# when present rather than requiring a second Blender Python environment.
_conda_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if _conda_site.is_dir() and str(_conda_site) not in sys.path:
    sys.path.append(str(_conda_site))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_lib import (  # noqa: E402
    ROOT,
    add_studio,
    arch_loft,
    airfoil_wing,
    bevel,
    box,
    collection,
    cone,
    create_materials,
    cylinder,
    cylinder_between,
    decal_quad,
    ellipsoid,
    empty,
    export_model,
    loft,
    mesh_object,
    render_preview,
    reset_scene,
    torus,
    tube_path,
    wheel,
)

MODELS = ROOT / "assets" / "models"
PREVIEWS = MODELS / "previews"


def root_for(asset_id: str, target, label: str):
    root = empty("ROOT_" + asset_id, target)
    root["asset_id"] = asset_id
    root["asset_label"] = label
    root["units"] = "meters"
    root["blender_forward"] = "+Y"
    root["blender_up"] = "+Z"
    root["gltf_forward"] = "-Z"
    root["gltf_up"] = "+Y"
    root["origin"] = "ground center between the wheels"
    body = empty("BODY", target, root)
    body["part_role"] = "vehicle_body"
    interior = empty("INTERIOR", target, root)
    interior["part_role"] = "simple_interior"
    details = empty("DETAILS", target, root)
    details["part_role"] = "exterior_details"
    return root, body, interior, details


def fender(
    name: str,
    x: float,
    y: float,
    z: float,
    radius: float,
    width: float,
    material,
    target,
    parent,
    segments: int = 16,
):
    """A curved, solidified wheel arch rather than a box-shaped fender."""
    verts = []
    for i in range(segments + 1):
        angle = math.pi * i / segments
        for side in (-1, 1):
            verts.append((x + side * width * 0.5, y + radius * math.cos(angle), z + radius * math.sin(angle)))
    faces = []
    for i in range(segments):
        faces.append((i * 2, i * 2 + 1, (i + 1) * 2 + 1, (i + 1) * 2))
    obj = mesh_object(name, verts, faces, material, target, parent, smooth=True, uv=True)
    solid = obj.modifiers.new("Fender sheet thickness", "SOLIDIFY")
    solid.thickness = 0.045
    solid.offset = 0
    bevel = obj.modifiers.new("Rounded fender lip", "BEVEL")
    bevel.width = 0.012
    bevel.segments = 2
    return obj


def cowl_panel(
    name: str,
    outer_y: float,
    outer_z: float,
    inner_y: float,
    inner_z: float,
    width: float,
    material,
    target,
    parent,
):
    """Curved cowl closing the joint between hood and windshield."""
    verts = []
    rows, columns = 3, 9
    for row in range(rows):
        t = row / (rows - 1)
        y = outer_y * (1 - t) + inner_y * t
        z = outer_z * (1 - t) + inner_z * t
        for column in range(columns):
            u = -1 + 2 * column / (columns - 1)
            verts.append((u * width, y, z + 0.004 * (1 - u * u)))
    faces = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            faces.append((a, a + 1, a + 1 + columns, a + columns))
    obj = mesh_object(name, verts, faces, material, target, parent, smooth=True, uv=True)
    solid = obj.modifiers.new("Cowl panel thickness", "SOLIDIFY")
    solid.thickness = 0.008
    solid.offset = -1
    return obj


def seat(
    name: str,
    x: float,
    y: float,
    z: float,
    mats,
    target,
    parent,
    scale: float = 1.0,
):
    box(name + "_cushion", (x, y, z), (0.42 * scale, 0.48 * scale, 0.12 * scale), mats["Seat fabric"], target, parent, edge=0.055 * scale)
    box(
        name + "_back",
        (x, y - 0.20 * scale, z + 0.28 * scale),
        (0.42 * scale, 0.12 * scale, 0.58 * scale),
        mats["Seat fabric"],
        target,
        parent,
        rotation=(math.radians(-12), 0, 0),
        edge=0.055 * scale,
    )
    box(name + "_headrest", (x, y - 0.25 * scale, z + 0.59 * scale), (0.25 * scale, 0.11 * scale, 0.16 * scale), mats["Worn leather"], target, parent, edge=0.045 * scale)


def steering_wheel(
    name: str,
    x: float,
    y: float,
    z: float,
    mats,
    target,
    parent,
    radius: float = 0.15,
):
    torus(name + "_rim", (x, y, z), radius, 0.018, mats["Black"], target, parent, rotation=(math.pi / 2, 0, 0), major_segments=24, minor_segments=6)
    cylinder_between(name + "_column", (x, y + 0.25, z - 0.16), (x, y, z), 0.025, mats["Dark metal"], target, parent)
    cylinder_between(name + "_spoke_h", (x - radius * 0.85, y, z), (x + radius * 0.85, y, z), 0.012, mats["Chrome"], target, parent, vertices=8)
    cylinder_between(name + "_spoke_v", (x, y, z - radius * 0.85), (x, y, z + radius * 0.85), 0.012, mats["Chrome"], target, parent, vertices=8)


def build_car():
    reset_scene()
    mats = create_materials()
    target = collection("CLASSIC_COUPE")
    root, body, interior, details = root_for("classic_coupe", target, "Round classic coupe")

    # One continuous lower shell, with the cockpit opening cut into its top.
    sections = [
        {"y": -1.82, "rx": 0.28, "rz": 0.16, "zc": 0.58, "exponent": 0.85},
        {"y": -1.65, "rx": 0.66, "rz": 0.27, "zc": 0.61, "exponent": 0.85},
        {"y": -1.30, "rx": 0.84, "rz": 0.33, "zc": 0.61, "exponent": 0.85},
        {"y": -0.80, "rx": 0.88, "rz": 0.29, "zc": 0.58, "exponent": 0.82},
        {"y": 0.00, "rx": 0.88, "rz": 0.29, "zc": 0.58, "exponent": 0.82},
        {"y": 0.70, "rx": 0.84, "rz": 0.30, "zc": 0.60, "exponent": 0.82},
        {"y": 1.25, "rx": 0.76, "rz": 0.30, "zc": 0.60, "exponent": 0.85},
        {"y": 1.65, "rx": 0.55, "rz": 0.24, "zc": 0.58, "exponent": 0.85},
        {"y": 1.82, "rx": 0.28, "rz": 0.16, "zc": 0.56, "exponent": 0.85},
    ]
    hull = loft("Body_continuous_rounded_shell", sections, 24, mats["Teal paint"], target, body, open_top=(-1.25, 0.72))
    hull["part_role"] = "deformable_body_shell"
    solid = hull.modifiers.new("Body panel thickness", "SOLIDIFY")
    solid.thickness = 0.025
    solid.offset = -1

    cabin_sections = [
        {"y": 0.72, "width": 0.70, "base": 0.84, "top": 1.02},
        {"y": 0.34, "width": 0.76, "base": 0.86, "top": 1.46},
        {"y": -0.35, "width": 0.78, "base": 0.86, "top": 1.50},
        {"y": -0.88, "width": 0.74, "base": 0.84, "top": 1.40},
        {"y": -1.30, "width": 0.64, "base": 0.82, "top": 1.02},
    ]
    cabin = arch_loft("Body_curved_cabin_and_pillars", cabin_sections, mats["Teal paint"], target, body, mats["Glass"], glass_bands=(1, 2), glass_end_bands=(0, 3))
    cabin["part_role"] = "deformable_cabin"
    cowl_panel("Body_front_cowl", 0.72, 0.84, 0.72, 1.045, 0.70, mats["Teal paint"], target, body)
    cowl_panel("Body_rear_cowl", -1.30, 0.82, -1.30, 1.045, 0.64, mats["Teal paint"], target, body)
    # B pillars divide the side glass into the classic two-window cabin.
    for side in (-1, 1):
        tube_path("Body_B_pillar_" + str(side), [(side * 0.77, -0.25, 1.02), (side * 0.68, -0.25, 1.38)], 0.018, mats["Teal paint"], target, body)

    # Rounded fenders follow the wheel arches and visually merge into the hull.
    for side in (-1, 1):
        for axle, y in (("front", 1.25), ("rear", -1.25)):
            fender(f"Body_{axle}_fender_{side}", side * 0.91, y, 0.36, 0.43, 0.27, mats["Teal paint"], target, body)
            wheel(f"WHEEL_{'F' if axle == 'front' else 'R'}_{'L' if side < 0 else 'R'}", (side * 0.91, y, 0.36), 0.36, 0.24, target, root, mats, tread=True, spokes=5)

    # Simple but readable interior, visible through the transparent cabin.
    box("Interior_floor", (0, -0.20, 0.82), (1.25, 1.72, 0.06), mats["Dark metal"], target, interior, edge=0.04)
    seat("Interior_driver", -0.34, -0.20, 0.88, mats, target, interior, scale=0.85)
    seat("Interior_passenger", 0.34, -0.20, 0.88, mats, target, interior, scale=0.85)
    box("Interior_dashboard", (0, 0.50, 1.02), (1.16, 0.22, 0.18), mats["Dark metal"], target, interior, edge=0.065)
    for x in (-0.25, 0.25):
        cylinder("Interior_gauge_" + str(x), (x, 0.37, 1.09), 0.067, 0.025, mats["Instrument face"], target, interior, vertices=16, rotation=(math.pi / 2, 0, 0))
    steering_wheel("Interior_steering", -0.34, 0.25, 1.12, mats, target, interior, radius=0.14)
    cylinder_between("Interior_gear_lever", (0.10, 0.20, 0.86), (0.10, 0.12, 1.04), 0.015, mats["Chrome"], target, interior, vertices=8)
    ellipsoid("Interior_gear_knob", (0.10, 0.12, 1.05), (0.035, 0.035, 0.035), mats["Black"], target, interior, segments=12, rings=6)

    # Bumpers, lamps, vents, mirrors, and printed door decals.
    tube_path("Details_front_bumper", [(-0.72, 1.82, 0.43), (-0.45, 1.91, 0.43), (0, 1.94, 0.43), (0.45, 1.91, 0.43), (0.72, 1.82, 0.43)], 0.035, mats["Chrome"], target, details, curved=True)
    tube_path("Details_rear_bumper", [(-0.68, -1.78, 0.43), (-0.40, -1.87, 0.43), (0, -1.90, 0.43), (0.40, -1.87, 0.43), (0.68, -1.78, 0.43)], 0.035, mats["Chrome"], target, details, curved=True)
    for side in (-1, 1):
        cylinder("Details_headlight_rim_" + str(side), (side * 0.43, 1.70, 0.70), 0.135, 0.09, mats["Chrome"], target, details, vertices=20, rotation=(math.pi / 2, 0, 0), edge=0.01)
        cylinder("Details_headlight_lens_" + str(side), (side * 0.43, 1.755, 0.70), 0.108, 0.018, mats["Warm light"], target, details, vertices=20, rotation=(math.pi / 2, 0, 0))
        cylinder("Details_rear_lamp_" + str(side), (side * 0.52, -1.70, 0.66), 0.075, 0.035, mats["Red light"], target, details, vertices=16, rotation=(math.pi / 2, 0, 0))
        cylinder_between("Details_mirror_arm_" + str(side), (side * 0.76, 0.52, 1.10), (side * 0.98, 0.52, 1.17), 0.018, mats["Dark metal"], target, details)
        ellipsoid("Details_mirror_" + str(side), (side * 1.00, 0.52, 1.18), (0.065, 0.045, 0.085), mats["Dark glass"], target, details, segments=12, rings=6)
        decal_quad("Details_door_number_" + str(side), (side * 0.895, 0.02, 0.72), (0, side, 0), (0, 0, 1), 0.72, 0.36, mats["07 decal"], target, details)
        tube_path("Details_door_handle_" + str(side), [(side * 0.89, 0.20, 0.91), (side * 0.89, 0.36, 0.91)], 0.018, mats["Chrome"], target, details)
    for i in range(5):
        cylinder_between("Details_rear_vent_" + str(i), (-0.31, -1.70, 0.73 + i * 0.045), (0.31, -1.70, 0.73 + i * 0.045), 0.012, mats["Dark metal"], target, details, vertices=8)
    box("Details_front_plate", (0, 1.91, 0.49), (0.42, 0.025, 0.14), mats["Dark metal"], target, details, edge=0.015)
    # The plate lettering is geometry, so it remains legible in any glTF viewer.
    from model_lib import text_mesh
    text_mesh("Details_front_plate_text", "RACETRAL", (0, 1.927, 0.49), 0.052, mats["Ivory paint"], target, details, u=(-1, 0, 0), v=(0, 0, 1), normal=(0, 1, 0))

    root["description"] = "Continuous rounded classic coupe with curved fenders, glass cabin, simple two-seat interior, and four separate wheel assemblies."
    MODELS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    export_model(target, root, MODELS / "classic_coupe.blend", MODELS / "classic_coupe.glb")
    add_studio(collection("PREVIEW_" + root.name), root.name, 5.3, camera_location=(5.8, 7.5, 4.4), target_point=(0, 0, 0.75))
    render_preview(PREVIEWS / "classic_coupe.png")
    print("BUILT classic_coupe")


def wing_stripes(stations, target, parent, mats):
    verts = []
    for station in stations:
        x, center, chord, z, thickness = station["x"], station["center_y"], station["chord"], station["z"], station["thickness"]
        for along in (-0.10, -0.02):
            verts.append((x, center + chord * along, z + thickness * 1.02 + 0.003))
    faces = []
    for i in range(len(stations) - 1):
        faces.append((i * 2, i * 2 + 1, (i + 1) * 2 + 1, (i + 1) * 2))
    return mesh_object("Wing_painted_red_stripe", verts, faces, mats["Red paint"], target, parent, smooth=False, uv=True)


def fuselage_stripes(sections, target, parent, mats):
    """Flush painted side stripes following the elliptical fuselage skin."""
    for side in (-1, 1):
        verts = []
        for section in sections[2:-1]:
            for z in (0.752, 0.788):
                normalized = (z - section["zc"]) / section["rz"]
                x = section["rx"] * math.sqrt(max(0.0, 1.0 - normalized * normalized)) + 0.004
                verts.append((side * x, section["y"], z))
        faces = []
        for i in range(len(sections[2:-1]) - 1):
            faces.append((i * 2, i * 2 + 1, (i + 1) * 2 + 1, (i + 1) * 2))
        mesh_object("Details_fuselage_paint_stripe_" + str(side), verts, faces, mats["Red paint"], target, parent, smooth=True, uv=True)


def vertical_tail(target, parent, mats):
    # A thick, rounded silhouette in the YZ plane, not a flat rectangular fin.
    outline = [(-2.95, 0.94), (-2.82, 1.48), (-2.48, 1.88), (-2.18, 1.92), (-1.82, 1.48), (-1.72, 0.94)]
    verts = []
    for x in (-0.055, 0.055):
        verts.extend((x, y, z) for y, z in outline)
    n = len(outline)
    faces = [tuple(reversed(range(n))), tuple(n + i for i in range(n))]
    for i in range(n):
        faces.append((i, (i + 1) % n, n + (i + 1) % n, n + i))
    obj = mesh_object("Tail_vertical_stabilizer", verts, faces, mats["Ivory paint"], target, parent, smooth=True, uv=True)
    bevel(obj, 0.025, 2)
    # Red rudder insert follows the rear edge of the fin.
    for side in (-1, 1):
        tube_path("Tail_red_rudder_stripe_" + str(side), [(side * 0.060, -2.82, 1.10), (side * 0.060, -2.72, 1.52), (side * 0.060, -2.48, 1.82)], 0.012, mats["Red paint"], target, parent, curved=True)
    return obj


def propeller_blade(name, target, parent, mats, angle: float):
    outline = [(-0.065, 0.12), (-0.12, 0.34), (-0.095, 0.82), (-0.035, 1.02), (0.035, 1.02), (0.095, 0.82), (0.12, 0.34), (0.065, 0.12)]
    # The hub is 0.91 m above the ground; keep both blade tips clear of it.
    outline = [(x, z * 0.78) for x, z in outline]
    verts = []
    for y in (-0.025, 0.025):
        for x, z in outline:
            # Rotate the blade in the XZ plane around the propeller hub.
            xr = x * math.cos(angle) + z * math.sin(angle)
            zr = -x * math.sin(angle) + z * math.cos(angle)
            verts.append((xr, y, zr))
    n = len(outline)
    faces = [tuple(reversed(range(n))), tuple(n + i for i in range(n))]
    for i in range(n):
        faces.append((i, (i + 1) % n, n + (i + 1) % n, n + i))
    obj = mesh_object(name, verts, faces, mats["Dark metal"], target, parent, smooth=True, uv=True)
    bevel(obj, 0.012, 2)
    return obj


def build_plane():
    reset_scene()
    mats = create_materials()
    target = collection("LIGHT_AIRCRAFT")
    root, body, interior, details = root_for("light_aircraft", target, "Single-engine light aircraft")

    fuselage_sections = [
        {"y": -3.00, "rx": 0.07, "rz": 0.10, "zc": 0.86},
        {"y": -2.60, "rx": 0.16, "rz": 0.22, "zc": 0.87},
        {"y": -2.00, "rx": 0.28, "rz": 0.35, "zc": 0.90},
        {"y": -1.20, "rx": 0.42, "rz": 0.43, "zc": 0.94},
        {"y": -0.30, "rx": 0.50, "rz": 0.36, "zc": 0.91},
        {"y": 0.60, "rx": 0.52, "rz": 0.36, "zc": 0.91},
        {"y": 1.50, "rx": 0.48, "rz": 0.48, "zc": 0.96},
        {"y": 2.30, "rx": 0.42, "rz": 0.44, "zc": 0.94},
        {"y": 2.85, "rx": 0.35, "rz": 0.37, "zc": 0.92},
        {"y": 3.05, "rx": 0.24, "rz": 0.27, "zc": 0.91},
    ]
    fuselage = loft("Body_continuous_fuselage", fuselage_sections, 24, mats["Ivory paint"], target, body, open_top=(-0.75, 1.15))
    fuselage["part_role"] = "deformable_fuselage"
    solid = fuselage.modifiers.new("Fuselage skin thickness", "SOLIDIFY")
    solid.thickness = 0.022
    solid.offset = -1

    canopy_sections = [
        {"y": -0.75, "width": 0.25, "base": 1.25, "top": 1.38},
        {"y": -0.35, "width": 0.43, "base": 1.25, "top": 1.83},
        {"y": 0.45, "width": 0.45, "base": 1.25, "top": 1.94},
        {"y": 1.10, "width": 0.35, "base": 1.25, "top": 1.65},
        {"y": 1.35, "width": 0.20, "base": 1.25, "top": 1.39},
    ]
    canopy = arch_loft("Body_curved_transparent_canopy", canopy_sections, mats["Glass"], target, body)
    canopy["part_role"] = "deformable_canopy"
    # Canopy longerons and three lightweight ribs.
    for side in (-1, 1):
        tube_path("Canopy_longeron_" + str(side), [(side * s["width"], s["y"], s["base"]) for s in canopy_sections], 0.018, mats["Dark metal"], target, body, curved=True)
    for index in (1, 2, 3):
        s = canopy_sections[index]
        w, base, top, y = s["width"], s["base"], s["top"], s["y"]
        rib = [(-w, y, base), (-w, y, base + (top - base) * 0.30), (-w * 0.91, y, top - (top - base) * 0.06), (-w * 0.58, y, top), (0, y, top + (top - base) * 0.035), (w * 0.58, y, top), (w * 0.91, y, top - (top - base) * 0.06), (w, y, base + (top - base) * 0.30), (w, y, base)]
        tube_path("Canopy_rib_" + str(index), rib, 0.016, mats["Dark metal"], target, body)

    # Continuous low wing, with dihedral, taper, and a painted stripe.
    stations = [
        {"x": x, "center_y": 0.15 - 0.30 * (abs(x) / 4.0) ** 1.4, "chord": 1.80 - 1.25 * (abs(x) / 4.0) ** 1.2, "z": 0.80 + 0.22 * (abs(x) / 4.0), "thickness": 0.12 - 0.075 * (abs(x) / 4.0)}
        for x in (-4.0, -3.6, -2.4, -1.0, 0.0, 1.0, 2.4, 3.6, 4.0)
    ]
    wing = airfoil_wing("Body_continuous_wing", stations, mats["Ivory paint"], target, body)
    wing["part_role"] = "deformable_wing"
    wing_stripes(stations, target, body, mats)
    tail_stations = [
        {"x": x, "center_y": -2.35, "chord": 0.78 - 0.30 * (abs(x) / 1.35), "z": 0.94 + 0.03 * (abs(x) / 1.35), "thickness": 0.045}
        for x in (-1.35, -1.10, 0.0, 1.10, 1.35)
    ]
    airfoil_wing("Body_continuous_tailplane", tail_stations, mats["Ivory paint"], target, body)
    vertical_tail(target, body, mats)
    for side in (-1, 1):
        ellipsoid("Details_navigation_light_" + str(side), (side * 4.02, -0.15, 1.03), (0.065, 0.065, 0.065), mats["Red light" if side < 0 else "Green light"], target, details, segments=12, rings=6)
        decal_quad("Details_registration_" + str(side), (side * 0.515, 0.0, 0.98), (0, side, 0), (0, 0, 1), 0.68, 0.34, mats["R-01 decal"], target, details)

    fuselage_stripes(fuselage_sections, target, details, mats)

    # Two-seat cockpit and simple flight controls.
    box("Interior_floor", (0, 0.15, 0.86), (0.76, 1.70, 0.05), mats["Dark metal"], target, interior, edge=0.03)
    seat("Interior_left_seat", -0.22, 0.05, 0.98, mats, target, interior, scale=0.78)
    seat("Interior_right_seat", 0.22, 0.05, 0.98, mats, target, interior, scale=0.78)
    box("Interior_dashboard", (0, 0.88, 1.16), (0.72, 0.18, 0.16), mats["Dark metal"], target, interior, edge=0.05)
    for x in (-0.20, 0.20):
        cylinder("Interior_flight_gauge_" + str(x), (x, 0.77, 1.22), 0.052, 0.02, mats["Instrument face"], target, interior, vertices=16, rotation=(math.pi / 2, 0, 0))
        steering_wheel("Interior_yoke_" + str(x), x, 0.60, 1.12, mats, target, interior, radius=0.085)

    # Fixed tricycle landing gear with independent wheel nodes.
    wheel("WHEEL_MAIN_L", (-0.72, 0.15, 0.27), 0.27, 0.16, target, root, mats, tread=False, spokes=5)
    wheel("WHEEL_MAIN_R", (0.72, 0.15, 0.27), 0.27, 0.16, target, root, mats, tread=False, spokes=5)
    wheel("WHEEL_NOSE", (0, 2.25, 0.18), 0.18, 0.12, target, root, mats, tread=False, spokes=4)
    for side in (-1, 1):
        cylinder_between("Details_main_gear_strut_" + str(side), (side * 0.32, 0.15, 0.78), (side * 0.72, 0.15, 0.30), 0.035, mats["Chrome"], target, details)
        cylinder_between("Details_main_gear_brace_" + str(side), (side * 0.35, -0.20, 0.72), (side * 0.72, 0.15, 0.30), 0.022, mats["Dark metal"], target, details)
    cylinder_between("Details_nose_gear_strut", (0, 2.15, 0.76), (0, 2.25, 0.20), 0.032, mats["Chrome"], target, details)

    # Propeller and spinner are separate for future visual inspection/animation.
    prop = empty("PROPELLER", target, root, (0, 3.20, 0.91))
    prop["part_role"] = "propeller"
    cone("Propeller_spinner", (0, 0.18, 0), 0.18, 0.025, 0.42, mats["Chrome"], target, prop, vertices=20, rotation=(-math.pi / 2, 0, 0))
    cylinder("Propeller_hub", (0, 0, 0), 0.12, 0.16, mats["Dark metal"], target, prop, vertices=16, rotation=(math.pi / 2, 0, 0))
    propeller_blade("Propeller_blade_upper", target, prop, mats, 0)
    propeller_blade("Propeller_blade_lower", target, prop, mats, math.pi)
    # Small cowling vents and exhausts break up the nose without boxing it in.
    for side in (-1, 1):
        for i in range(4):
            box("Details_cowling_vent_" + str(side) + "_" + str(i), (side * 0.40, 2.45 + i * 0.10, 1.02), (0.018, 0.065, 0.13), mats["Dark metal"], target, details, edge=0.006)
        tube_path("Details_exhaust_" + str(side), [(side * 0.35, 2.25, 0.70), (side * 0.43, 2.50, 0.62), (side * 0.40, 2.75, 0.62)], 0.027, mats["Dark metal"], target, details, curved=True)

    root["description"] = "Smooth light aircraft with a continuous fuselage and airfoil wing, transparent canopy, two-seat interior, fixed landing gear, and separate propeller."
    MODELS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    export_model(target, root, MODELS / "light_aircraft.blend", MODELS / "light_aircraft.glb")
    add_studio(collection("PREVIEW_" + root.name), root.name, 9.0, camera_location=(8.5, 10.5, 6.0), target_point=(0, 0, 0.85))
    render_preview(PREVIEWS / "light_aircraft.png")
    print("BUILT light_aircraft")


def hood_number_decal(target, parent, mats):
    """Conform the printed number to the curved hood instead of floating it."""
    verts = []
    columns, rows = 7, 5
    for row in range(rows):
        v = -1 + 2 * row / (rows - 1)
        y = 1.08 - v * 0.16
        t = (y - 0.65) / 0.85
        hood_width = 0.62 - 0.14 * t
        for column in range(columns):
            u = -1 + 2 * column / (columns - 1)
            x = -u * 0.32
            normalized = x / hood_width
            z = 0.73 + 0.08 * t + 0.045 * (1 - normalized * normalized) + 0.008
            verts.append((x, y, z))
    faces = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            faces.append((a, a + 1, a + 1 + columns, a + columns))
    obj = mesh_object("Details_hood_number", verts, faces, mats["12 decal"], target, parent, smooth=True, uv=False)
    layer = obj.data.uv_layers.new(name="UVMap")
    for polygon in obj.data.polygons:
        for loop_index in polygon.loop_indices:
            vertex_index = obj.data.loops[loop_index].vertex_index
            row, column = divmod(vertex_index, columns)
            layer.data[loop_index].uv = (column / (columns - 1), row / (rows - 1))
    return obj


def coil_spring(name, x, y, z, height, target, parent, mats):
    points = []
    turns = 5
    for i in range(turns * 12 + 1):
        t = i / (turns * 12)
        angle = t * turns * 2 * math.pi
        points.append((x + 0.065 * math.cos(angle), y + 0.065 * math.sin(angle), z + height * t))
    tube_path(name, points, 0.012, mats["Red paint"], target, parent)


def hood_panel(target, parent, mats):
    verts = []
    rows, columns = 7, 7
    for row in range(rows):
        t = row / (rows - 1)
        y = 0.65 + 0.85 * t
        width = 0.62 - 0.14 * t
        for column in range(columns):
            u = -1 + 2 * column / (columns - 1)
            z = 0.73 + 0.08 * t + 0.045 * (1 - u * u)
            verts.append((u * width, y, z))
    faces = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            faces.append((a, a + 1, a + 1 + columns, a + columns))
    obj = mesh_object("Body_single_curved_hood", verts, faces, mats["Ochre paint"], target, parent, smooth=True, uv=True)
    solid = obj.modifiers.new("Hood panel thickness", "SOLIDIFY")
    solid.thickness = 0.035
    solid.offset = -1
    bevel(obj, 0.015, 2)
    return obj


def build_buggy():
    reset_scene()
    mats = create_materials()
    target = collection("TUBE_BUGGY")
    root, body, interior, details = root_for("tube_buggy", target, "Exposed-tube dune buggy")
    frame = empty("CHASSIS_TUBES", target, root)
    frame["part_role"] = "tubular_chassis"

    # Minimal floor pan, ladder rails, cross members, and driveline.
    box("Chassis_floor_pan", (0, 0, 0.40), (1.15, 2.35, 0.10), mats["Dark metal"], target, frame, edge=0.065)
    for side in (-1, 1):
        cylinder_between("Chassis_longitudinal_rail_" + str(side), (side * 0.58, -1.40, 0.44), (side * 0.58, 1.40, 0.44), 0.045, mats["Dark metal"], target, frame)
    for y in (-1.35, -0.45, 0.45, 1.35):
        cylinder_between("Chassis_crossmember_" + str(y), (-0.58, y, 0.44), (0.58, y, 0.44), 0.035, mats["Dark metal"], target, frame)
    cylinder_between("Chassis_central_spine", (0, -1.45, 0.48), (0, 1.45, 0.48), 0.065, mats["Brushed metal"], target, frame)
    cylinder_between("Chassis_drive_shaft", (0, -1.20, 0.50), (0, 1.20, 0.50), 0.032, mats["Chrome"], target, frame)
    for y in (-1.15, 1.15):
        cylinder_between("Chassis_axle_" + str(y), (-1.0, y, 0.43), (1.0, y, 0.43), 0.045, mats["Dark metal"], target, frame)

    # The cage is intentionally visible: no roof panel and no full body shell.
    cage_paths = [
        ("main_hoop", [(-0.65, -0.72, 0.43), (-0.72, -0.65, 1.25), (-0.58, -0.62, 1.48), (0.58, -0.62, 1.48), (0.72, -0.65, 1.25), (0.65, -0.72, 0.43)], True),
        ("front_hoop", [(-0.62, 0.62, 0.43), (-0.68, 0.52, 1.18), (-0.52, 0.48, 1.36), (0.52, 0.48, 1.36), (0.68, 0.52, 1.18), (0.62, 0.62, 0.43)], True),
        ("roof_left", [(-0.58, -0.62, 1.48), (-0.52, 0.48, 1.36)], False),
        ("roof_right", [(0.58, -0.62, 1.48), (0.52, 0.48, 1.36)], False),
        ("side_brace_left", [(-0.65, -0.72, 0.43), (-0.68, 0.52, 1.18)], False),
        ("side_brace_right", [(0.65, -0.72, 0.43), (0.68, 0.52, 1.18)], False),
        ("rear_diagonal", [(-0.65, -0.72, 0.43), (0.65, -0.72, 1.25)], False),
        ("front_bumper", [(-0.85, 1.55, 0.42), (-0.55, 1.72, 0.42), (0.55, 1.72, 0.42), (0.85, 1.55, 0.42)], True),
        ("rear_bumper", [(-0.82, -1.48, 0.42), (-0.50, -1.65, 0.42), (0.50, -1.65, 0.42), (0.82, -1.48, 0.42)], True),
    ]
    for name, points, curved in cage_paths:
        tube_path("Chassis_cage_" + name, points, 0.037, mats["Dark metal"], target, frame, curved=curved)

    # Small painted panels leave the cockpit and mechanical internals exposed.
    hood_panel(target, body, mats)
    box("Body_front_nose", (0, 1.48, 0.67), (0.84, 0.18, 0.26), mats["Ochre paint"], target, body, edge=0.075)
    for side in (-1, 1):
        box("Body_side_skirt_" + str(side), (side * 0.62, -0.05, 0.57), (0.055, 1.05, 0.25), mats["Ochre paint"], target, body, edge=0.025)
        fender("Body_front_fender_" + str(side), side * 0.98, 1.15, 0.43, 0.50, 0.30, mats["Dark metal"], target, body)
        fender("Body_rear_fender_" + str(side), side * 0.98, -1.15, 0.43, 0.50, 0.30, mats["Dark metal"], target, body)
        wheel("WHEEL_FRONT_" + ("L" if side < 0 else "R"), (side * 0.98, 1.15, 0.43), 0.43, 0.28, target, root, mats, tread=True, spokes=6)
        wheel("WHEEL_REAR_" + ("L" if side < 0 else "R"), (side * 0.98, -1.15, 0.43), 0.43, 0.28, target, root, mats, tread=True, spokes=6)
        # Exposed A-arms and coil-over suspension at each corner.
        for y in (1.15, -1.15):
            cylinder_between(f"Suspension_upper_arm_{side}_{y}", (side * 0.45, y - 0.25, 0.52), (side * 0.94, y, 0.43), 0.022, mats["Brushed metal"], target, details)
            cylinder_between(f"Suspension_lower_arm_{side}_{y}", (side * 0.45, y + 0.25, 0.38), (side * 0.94, y, 0.43), 0.022, mats["Brushed metal"], target, details)
            cylinder_between(f"Suspension_shock_{side}_{y}", (side * 0.73, y, 0.48), (side * 0.73, y, 0.94), 0.032, mats["Chrome"], target, details)
            coil_spring(f"Suspension_spring_{side}_{y}", side * 0.73, y, 0.50, 0.38, target, details, mats)

    # Rear engine, transmission, tank, and exhaust are deliberately visible.
    box("Engine_block", (0, -1.15, 0.68), (0.65, 0.55, 0.38), mats["Dark metal"], target, details, edge=0.06)
    for side in (-1, 1):
        box("Engine_cylinder_head_" + str(side), (side * 0.22, -1.15, 0.93), (0.22, 0.35, 0.18), mats["Brushed metal"], target, details, edge=0.035)
        tube_path("Engine_exhaust_" + str(side), [(side * 0.30, -1.15, 0.70), (side * 0.48, -1.35, 0.58), (side * 0.48, -1.62, 0.58)], 0.035, mats["Brushed metal"], target, details, curved=True)
    cylinder("Engine_air_filter", (0, -1.15, 1.12), 0.16, 0.28, mats["Dark metal"], target, details, vertices=20, rotation=(0, math.pi / 2, 0), edge=0.02)
    ellipsoid("Details_fuel_tank", (0, -0.67, 0.72), (0.38, 0.30, 0.22), mats["Brushed metal"], target, details, segments=16, rings=8)

    # Open two-seat cockpit with a small dashboard and steering wheel.
    seat("Interior_driver", -0.32, -0.20, 0.66, mats, target, interior, scale=0.95)
    seat("Interior_passenger", 0.32, -0.20, 0.66, mats, target, interior, scale=0.95)
    box("Interior_dashboard", (0, 0.48, 0.88), (1.0, 0.18, 0.16), mats["Dark metal"], target, interior, edge=0.045)
    for x in (-0.20, 0.20):
        cylinder("Interior_gauge_" + str(x), (x, 0.37, 0.95), 0.055, 0.02, mats["Instrument face"], target, interior, vertices=16, rotation=(math.pi / 2, 0, 0))
    steering_wheel("Interior_steering", -0.32, 0.27, 1.00, mats, target, interior, radius=0.14)

    # Lamps and a single printed hood number complete the reference-like look.
    for side in (-1, 1):
        cylinder("Details_headlight_rim_" + str(side), (side * 0.43, 1.52, 0.87), 0.12, 0.08, mats["Chrome"], target, details, vertices=20, rotation=(math.pi / 2, 0, 0), edge=0.01)
        cylinder("Details_headlight_lens_" + str(side), (side * 0.43, 1.57, 0.87), 0.095, 0.018, mats["Warm light"], target, details, vertices=20, rotation=(math.pi / 2, 0, 0))
        cylinder("Details_rear_lamp_" + str(side), (side * 0.48, -1.52, 0.65), 0.065, 0.03, mats["Red light"], target, details, vertices=16, rotation=(math.pi / 2, 0, 0))
    hood_number_decal(target, details, mats)

    root["description"] = "Minimal exposed tubular chassis with visible suspension, driveline and engine, small painted panels, open two-seat cockpit, and four wheel assemblies."
    MODELS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    export_model(target, root, MODELS / "tube_buggy.blend", MODELS / "tube_buggy.glb")
    add_studio(collection("PREVIEW_" + root.name), root.name, 5.5, camera_location=(5.8, 7.5, 4.5), target_point=(0, 0, 0.75))
    render_preview(PREVIEWS / "tube_buggy.png")
    print("BUILT tube_buggy")


def main():
    # Allow a single model to be rebuilt while iterating on its silhouette.
    requested = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    builders = {"car": build_car, "plane": build_plane, "buggy": build_buggy}
    for name, builder in builders.items():
        if not requested or name in requested:
            builder()
    print("Vehicle asset build complete")


if __name__ == "__main__":
    main()
