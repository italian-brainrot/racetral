#!/usr/bin/env python3
"""Generate the small, tileable PBR texture set used by the vehicle models.

Run with the system Python (Pillow and NumPy are sufficient).  The Blender
build script only reads these PNGs, so the exported GLBs have no procedural
material dependencies.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "models" / "textures"
SIZE = 512


def noise(rng: np.random.Generator, scale: int, size: int = SIZE) -> np.ndarray:
    """Smooth, deterministic value noise in [0, 1]."""
    small = rng.random((scale, scale), dtype=np.float32)
    image = Image.fromarray(np.uint8(small * 255), "L").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def save_set(name: str, rgb: tuple[int, int, int], roughness: float, kind: str) -> None:
    rng = np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(name)))
    fine = rng.random((SIZE, SIZE), dtype=np.float32)
    medium = noise(rng, 24)
    broad = noise(rng, 6)
    height = 0.50 * fine + 0.32 * medium + 0.18 * broad

    if kind == "paint":
        # Mostly clean paint, with very sparse handling marks rather than a
        # uniformly dirty surface.
        variation = (fine - 0.5) * 2.0 + (medium - 0.5) * 3.0 + (broad - 0.5) * 2.0
        height = 0.15 * height
        rough = np.clip(roughness + (medium - 0.5) * 0.10 + (fine - 0.5) * 0.035, 0.08, 0.95)
        normal_strength = 0.32
    elif kind == "rubber":
        variation = (fine - 0.5) * 12.0 + (medium - 0.5) * 8.0
        rough = np.clip(roughness + (fine - 0.5) * 0.12, 0.35, 1.0)
        normal_strength = 1.25
    elif kind == "fabric":
        # A woven pattern at a scale that survives mipmapping.
        yy, xx = np.mgrid[0:SIZE, 0:SIZE]
        weave = ((xx % 8 < 4).astype(np.float32) * 0.5 + (yy % 8 < 4).astype(np.float32) * 0.5)
        variation = (fine - 0.5) * 9.0 + (weave - 0.5) * 13.0
        height = 0.35 * height + 0.65 * weave
        rough = np.clip(roughness + (fine - 0.5) * 0.12, 0.4, 1.0)
        normal_strength = 0.85
    elif kind == "metal":
        # Fine brushed lines plus broader oxidation.
        yy, xx = np.mgrid[0:SIZE, 0:SIZE]
        brush = np.sin(yy * 0.72 + noise(rng, 12) * 4.0) * 0.5 + 0.5
        variation = (fine - 0.5) * 5.0 + (brush - 0.5) * 7.0 + (broad - 0.5) * 5.0
        height = 0.25 * height + 0.75 * brush
        rough = np.clip(roughness + (brush - 0.5) * 0.16 + (broad - 0.5) * 0.08, 0.12, 0.95)
        normal_strength = 0.38
    else:
        variation = (fine - 0.5) * 8.0 + (medium - 0.5) * 5.0
        rough = np.clip(roughness + (fine - 0.5) * 0.10, 0.1, 1.0)
        normal_strength = 0.55

    base = np.empty((SIZE, SIZE, 3), dtype=np.float32)
    for channel, value in enumerate(rgb):
        base[:, :, channel] = np.clip(value + variation, 0, 255)
    Image.fromarray(np.uint8(base), "RGB").save(OUT / f"{name}_base.png")

    rough_image = np.uint8(np.clip(rough, 0, 1) * 255)
    Image.fromarray(rough_image, "L").save(OUT / f"{name}_roughness.png")

    # Convert a height field to a tangent-space normal map.  Rolling the
    # gradients keeps the texture tileable at its edges.
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * normal_strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * normal_strength
    dz = np.ones_like(height)
    length = np.sqrt(dx * dx + dy * dy + dz * dz)
    normal = np.stack((-dx / length, -dy / length, dz / length), axis=-1)
    normal = np.uint8(np.clip(normal * 0.5 + 0.5, 0, 1) * 255)
    Image.fromarray(normal, "RGB").save(OUT / f"{name}_normal.png")


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def save_decal(name: str, number: str, label: str, color: tuple[int, int, int]) -> None:
    image = Image.new("RGBA", (512, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    # A subtle offset gives the lettering a printed, slightly weathered edge.
    draw.text((256 + 3, 91 + 3), number, font=font(142), anchor="mm", fill=(20, 27, 27, 150))
    draw.text((256, 91), number, font=font(142), anchor="mm", fill=(*color, 255))
    draw.text((256, 211), label, font=font(30), anchor="mm", fill=(*color, 235))
    image.save(OUT / f"{name}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {
        "paint_teal": ((40, 105, 101), 0.36, "paint"),
        "paint_ivory": ((218, 211, 184), 0.40, "paint"),
        "paint_ochre": ((184, 132, 45), 0.43, "paint"),
        "paint_red": ((155, 55, 42), 0.38, "paint"),
        "rubber": ((30, 33, 32), 0.88, "rubber"),
        "metal": ((113, 120, 116), 0.32, "metal"),
        "dark_metal": ((40, 46, 45), 0.48, "metal"),
        "fabric": ((70, 60, 51), 0.90, "fabric"),
        "leather": ((91, 57, 39), 0.62, "fabric"),
    }
    for name, (rgb, roughness, kind) in sets.items():
        save_set(name, rgb, roughness, kind)
        print(f"generated {name}")
    save_decal("decal_07", "07", "RACETRAL", (232, 225, 198))
    save_decal("decal_12", "12", "RACETRAL", (30, 38, 36))
    save_decal("decal_r01", "R-01", "LIGHT AIRCRAFT", (40, 65, 63))
    print(f"textures written to {OUT}")


if __name__ == "__main__":
    main()
