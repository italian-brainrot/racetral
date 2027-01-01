#!/usr/bin/env python3
"""Assemble the three clean Blender sources into one inspection scene."""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_lib import ROOT, add_studio, collection, render_preview, reset_scene  # noqa: E402

MODELS = ROOT / "assets" / "models"
PREVIEWS = MODELS / "previews"


def main() -> None:
    reset_scene()
    entries = [
        ("classic_coupe.blend", "CLASSIC_COUPE", "ROOT_classic_coupe", -6.0),
        ("light_aircraft.blend", "LIGHT_AIRCRAFT", "ROOT_light_aircraft", 0.0),
        ("tube_buggy.blend", "TUBE_BUGGY", "ROOT_tube_buggy", 6.0),
    ]
    for filename, collection_name, root_name, y in entries:
        path = MODELS / filename
        with bpy.data.libraries.load(str(path), link=False) as (source, destination):
            if collection_name not in source.collections:
                raise RuntimeError(f"{collection_name} is missing from {path}")
            destination.collections = [collection_name]
        for appended in destination.collections:
            bpy.context.scene.collection.children.link(appended)
            root = next(obj for obj in appended.all_objects if obj.name == root_name)
            root.location = (0, y, 0)
            print(f"appended {root_name} at y={y}")

    # Keep the inspection lighting separate from the three spawn collections.
    preview = collection("SHOWROOM_PREVIEW")
    add_studio(preview, "Racetral vehicles", 17.5, camera_location=(12, 16, 10), target_point=(0, 0, 0.8))
    bpy.context.scene["asset_note"] = "Three spawnable vehicle collections; no gameplay is included."
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    output = MODELS / "racetral_vehicles.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    render_preview(PREVIEWS / "showroom.png")
    print(f"WROTE {output}")


if __name__ == "__main__":
    main()
