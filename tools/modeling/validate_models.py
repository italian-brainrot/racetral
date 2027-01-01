#!/usr/bin/env python3
"""Validate the self-contained GLB assets and write a small spawn manifest.

This intentionally inspects the exported files, not just the Blender scene, so
missing textures, cameras, or unnamed spawn roots are caught in CI/future work.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "assets" / "models"
ASSETS = {
    "classic_coupe": "ROOT_classic_coupe",
    "light_aircraft": "ROOT_light_aircraft",
    "tube_buggy": "ROOT_tube_buggy",
}


def read_glb(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path} is not a GLB file")
    version, declared_length = struct.unpack_from("<II", data, 4)
    if version != 2 or declared_length != len(data):
        raise ValueError(f"{path} has an invalid GLB header")
    offset = 12
    document = None
    while offset < len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_length]
        offset += chunk_length
        if chunk_type == 0x4E4F534A:  # JSON
            document = json.loads(chunk.decode("utf-8"))
            break
    if document is None:
        raise ValueError(f"{path} has no JSON chunk")
    return document


def identity_matrix() -> list[list[float]]:
    return [[1.0 if row == column else 0.0 for column in range(4)] for row in range(4)]


def multiply_matrices(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[row][k] * b[k][column] for k in range(4)) for column in range(4)] for row in range(4)]


def node_matrix(node: dict) -> list[list[float]]:
    if "matrix" in node:
        values = node["matrix"]  # glTF matrices are column-major.
        return [[values[column * 4 + row] for column in range(4)] for row in range(4)]
    translation = node.get("translation", [0.0, 0.0, 0.0])
    rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = node.get("scale", [1.0, 1.0, 1.0])
    x, y, z, w = rotation
    rotation_matrix = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix = identity_matrix()
    for row in range(3):
        for column in range(3):
            matrix[row][column] = rotation_matrix[row][column] * scale[column]
        matrix[row][3] = translation[row]
    return matrix


def transform_point(matrix: list[list[float]], point: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(matrix[row][column] * point[column] for column in range(3)) + matrix[row][3] for row in range(3))


def inspect_asset(asset_id: str, root_name: str) -> dict:
    glb_path = MODELS / f"{asset_id}.glb"
    blend_path = MODELS / f"{asset_id}.blend"
    if not blend_path.is_file() or blend_path.stat().st_size == 0:
        raise ValueError(f"Missing Blender source for {asset_id}")
    document = read_glb(glb_path)
    nodes = document.get("nodes", [])
    names = [node.get("name", "") for node in nodes]
    if root_name not in names:
        raise ValueError(f"{asset_id}: spawn root {root_name} is missing")
    if document.get("cameras"):
        raise ValueError(f"{asset_id}: preview cameras leaked into the asset GLB")
    images = document.get("images", [])
    external_images = [image.get("uri") for image in images if "bufferView" not in image or "uri" in image]
    if external_images:
        raise ValueError(f"{asset_id}: textures are not embedded: {external_images}")

    triangles = 0
    vertices = 0
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("mode", 4) != 4:
                continue
            position_index = primitive["attributes"]["POSITION"]
            position = document["accessors"][position_index]
            vertices += position["count"]
            if "indices" in primitive:
                triangles += document["accessors"][primitive["indices"]]["count"] // 3
            else:
                triangles += position["count"] // 3
    # Transform each mesh's local AABB through the glTF node hierarchy.  This
    # accounts for wheel/propeller placements instead of mixing local bounds.
    minimum = [float("inf")] * 3
    maximum = [float("-inf")] * 3
    children = {child for node in nodes for child in node.get("children", [])}
    scene_roots = document.get("scenes", [{}])[document.get("scene", 0)].get("nodes", [i for i in range(len(nodes)) if i not in children])

    def visit(node_index: int, parent: list[list[float]]) -> None:
        node = nodes[node_index]
        world = multiply_matrices(parent, node_matrix(node))
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]].get("primitives", []):
                position = document["accessors"][primitive["attributes"]["POSITION"]]
                if "min" not in position or "max" not in position:
                    continue
                low, high = position["min"], position["max"]
                for x in (low[0], high[0]):
                    for y in (low[1], high[1]):
                        for z in (low[2], high[2]):
                            point = transform_point(world, (x, y, z))
                            for axis in range(3):
                                minimum[axis] = min(minimum[axis], point[axis])
                                maximum[axis] = max(maximum[axis], point[axis])
        for child in node.get("children", []):
            visit(child, world)

    for scene_root in scene_roots:
        visit(scene_root, identity_matrix())
    if not triangles:
        raise ValueError(f"{asset_id}: no triangle meshes found")
    if any(value == float("inf") for value in minimum):
        raise ValueError(f"{asset_id}: position bounds are missing")
    if minimum[1] < -0.03:
        raise ValueError(f"{asset_id}: geometry extends below the spawn ground plane: {minimum[1]}")

    ground_clearance = round(minimum[1], 4)
    if ground_clearance == 0:
        ground_clearance = 0.0
    wheels = [node.get("name", "") for node in nodes if node.get("extras", {}).get("part_role") == "wheel"]
    propeller = [node.get("name", "") for node in nodes if node.get("extras", {}).get("part_role") == "propeller"]
    return {
        "id": asset_id,
        "blend": f"assets/models/{asset_id}.blend",
        "glb": f"assets/models/{asset_id}.glb",
        "root_node": root_name,
        "forward_gltf": "-Z",
        "up_gltf": "+Y",
        "units": "meters",
        "triangles": triangles,
        "vertices": vertices,
        "nodes": len(nodes),
        "meshes": len(document.get("meshes", [])),
        "materials": len(document.get("materials", [])),
        "embedded_images": len(images),
        "dimensions_gltf_xyz": [round(maximum[i] - minimum[i], 4) for i in range(3)],
        "ground_clearance_gltf_y": ground_clearance,
        "wheel_nodes": wheels,
        "propeller_nodes": propeller,
    }


def main() -> None:
    manifest = {
        "coordinate_convention": {
            "blender": "+Y forward, +Z up",
            "gltf": "-Z forward, +Y up",
            "origin": "ground center between the wheels",
        },
        "models": [inspect_asset(asset_id, root) for asset_id, root in ASSETS.items()],
    }
    output = MODELS / "manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    for model in manifest["models"]:
        print(
            f"{model['id']}: {model['triangles']} triangles, "
            f"{model['embedded_images']} embedded images, "
            f"{len(model['wheel_nodes'])} wheels"
        )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
