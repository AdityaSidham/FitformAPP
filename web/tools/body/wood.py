#!/usr/bin/env python3
"""Paints the lifting platform's planks (web/public/room/wood.webp). Needs numpy and pillow."""
from pathlib import Path

import numpy as np
from PIL import Image

WIDE, DEEP, PLANKS = 1536, 1248, 24  # pixels for 3.2 m by 2.6 m
rng = np.random.default_rng(7)


def noise(h, w, cells_y, cells_x):
    g = rng.random((cells_y + 2, cells_x + 2))
    y, x = np.linspace(0, cells_y, h, endpoint=False), np.linspace(0, cells_x, w, endpoint=False)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = (y - iy)[:, None], (x - ix)[None]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b, c, d = g[np.ix_(iy, ix)], g[np.ix_(iy, ix + 1)], g[np.ix_(iy + 1, ix)], g[np.ix_(iy + 1, ix + 1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


light, brown = np.array([212, 176, 128.0]), np.array([160, 114, 70.0])
out, wide = np.zeros((DEEP, WIDE, 3)), WIDE // PLANKS
for k in range(PLANKS):
    ends = [0, *sorted((np.array([0.33, 0.72]) + rng.uniform(-0.2, 0.2, 2)) * DEEP), DEEP]
    for top, bottom in zip(ends, ends[1:]):
        top, bottom = int(top), int(bottom)
        h = bottom - top
        x = np.arange(wide)[None] + 14 * noise(h, wide, 3, 1) + rng.uniform(0, 400)
        rings = 0.5 + 0.5 * np.sin(x * rng.uniform(0.16, 0.42) + 5 * noise(h, wide, 4, 2))
        fibre, fine = noise(h, wide, max(2, h // 90), wide // 2), noise(h, wide, max(2, h // 22), wide)
        dark = np.clip(0.30 * rings + 0.34 * fibre + 0.2 * fine + rng.uniform(-0.12, 0.2), 0, 1)[..., None]
        board = light * (1 - dark) + brown * dark
        edge = np.minimum(np.minimum(np.arange(wide), np.arange(wide)[::-1])[None], np.minimum(np.arange(h), np.arange(h)[::-1])[:, None])
        out[top:bottom, k * wide : (k + 1) * wide] = board * (0.42 + 0.58 * np.clip(edge / 1.6, 0, 1))[..., None]
scuffs = np.clip(noise(DEEP, WIDE, 60, 70) * noise(DEEP, WIDE, 7, 9) * 2.4 - 1.0, 0, 1)[..., None]  # chalk trodden into it
out = out * (1 - 0.3 * scuffs) + 226 * 0.3 * scuffs
folder = Path(__file__).resolve().parents[2] / "public" / "room"
folder.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(folder / "wood.webp", quality=78, method=6)
print((folder / "wood.webp").stat().st_size // 1024, "KB")
