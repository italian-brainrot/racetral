"""Build the simple annular soft-tire test asset in Blender.

Run with:
    blender --background --python tools/modeling/make_soft_wheel.py

The exported glTF uses the engine's local-Y cylinder axle convention.  The
mesh is a closed annulus, so the separate rigid rim remains visible through
its center when a scenario supplies a visual_shape override on the carrier.
"""
from pathlib import Path
import math
import sys
import bpy

# Some distrobox Blender builds use an isolated Python which omits the
# conda site-packages directory. Keep the asset script reproducible there.
try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    site_packages = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if site_packages.is_dir():
        sys.path.insert(0, str(site_packages))

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "assets" / "models" / "soft_wheel.glb"
SEGMENTS = 32
OUTER = 1.0
INNER = 0.46
HALF_HEIGHT = 0.5

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for datablock in list(bpy.data.meshes):
    if datablock.users == 0:
        bpy.data.meshes.remove(datablock)

# Blender Z becomes glTF Y during export. Build the axle along Blender Z.
vertices = []
for radius in (OUTER, INNER):
    for z in (-HALF_HEIGHT, HALF_HEIGHT):
        for index in range(SEGMENTS):
            angle = math.tau * index / SEGMENTS
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))

faces = []
def ring(radius_index: int, z_index: int, index: int) -> int:
    return (radius_index * 2 + z_index) * SEGMENTS + index

for index in range(SEGMENTS):
    following = (index + 1) % SEGMENTS
    # Outer and inner cylindrical walls.
    faces.append((ring(0, 0, index), ring(0, 0, following), ring(0, 1, following), ring(0, 1, index)))
    faces.append((ring(1, 0, following), ring(1, 0, index), ring(1, 1, index), ring(1, 1, following)))
    # Annular end caps.
    faces.append((ring(0, 0, following), ring(0, 0, index), ring(1, 0, index), ring(1, 0, following)))
    faces.append((ring(0, 1, index), ring(0, 1, following), ring(1, 1, following), ring(1, 1, index)))

mesh = bpy.data.meshes.new("soft_wheel_mesh")
mesh.from_pydata(vertices, [], faces)
mesh.update()
obj = bpy.data.objects.new("soft_tire", mesh)
bpy.context.collection.objects.link(obj)
obj["part_role"] = "soft_tire"
obj["axle_axis_local"] = "Y"
material = bpy.data.materials.new("Tire rubber")
material.diffuse_color = (0.14, 0.16, 0.20, 1.0)
material.use_nodes = True
material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.14, 0.16, 0.20, 1.0)
material.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.82
mesh.materials.append(material)
for polygon in mesh.polygons:
    polygon.use_smooth = True

bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=str(OUTPUT),
    export_format="GLB",
    use_selection=True,
    export_extras=True,
    export_yup=True,
    export_apply=True,
)
print(f"wrote {OUTPUT}")
