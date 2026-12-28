#!/usr/bin/env python3
"""Paints the planks of the lifting platform and of the gym's floor (web/public/room/{wood,planks}.webp). Needs numpy and pillow."""
from pathlib import Path

import numpy as np
from PIL import Image

FOLDER = Path(__file__).resolve().parents[2] / "public" / "room"


def noise(rng, h, w, cells_y, cells_x):
    g = rng.random((cells_y + 2, cells_x + 2))
    y, x = np.linspace(0, cells_y, h, endpoint=False), np.linspace(0, cells_x, w, endpoint=False)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = (y - iy)[:, None], (x - ix)[None]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b, c, d = g[np.ix_(iy, ix)], g[np.ix_(iy, ix + 1)], g[np.ix_(iy + 1, ix)], g[np.ix_(iy + 1, ix + 1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def planks(name, wide, deep, count, light, brown, seed, quality, joints=(0.33, 0.72), apart=(-0.12, 0.2), seam=0.42, chalk=0.3, round_and_round=False):
    """`round_and_round` makes the picture fit onto itself, so it can be laid side by side."""
    rng = np.random.default_rng(seed)
    light, brown, out, each = np.array(light, float), np.array(brown, float), np.zeros((deep, wide, 3)), wide // count
    for k in range(count):
        ends = [0, *sorted((np.array(joints) + rng.uniform(-0.2, 0.2, len(joints)) * (3 / (len(joints) + 1))) * deep), deep]
        for top, bottom in zip(ends, ends[1:]):
            top, bottom = int(top), int(bottom)
            h = bottom - top
            x = np.arange(each)[None] + 14 * noise(rng, h, each, 3, 1) + rng.uniform(0, 400)
            rings = 0.5 + 0.5 * np.sin(x * rng.uniform(0.16, 0.42) + 5 * noise(rng, h, each, 4, 2))
            fibre, fine = noise(rng, h, each, max(2, h // 90), each // 2), noise(rng, h, each, max(2, h // 22), each)
            dark = np.clip(0.30 * rings + 0.34 * fibre + 0.2 * fine + rng.uniform(*apart), 0, 1)[..., None]
            board = light * (1 - dark) + brown * dark
            edge = np.minimum(np.minimum(np.arange(each), np.arange(each)[::-1])[None], np.minimum(np.arange(h), np.arange(h)[::-1])[:, None])
            out[top:bottom, k * each : (k + 1) * each] = board * (seam + (1 - seam) * np.clip(edge / 1.6, 0, 1))[..., None]
        if round_and_round:
            out[:, k * each : (k + 1) * each] = np.roll(out[:, k * each : (k + 1) * each], rng.integers(deep), 0)
    if chalk:  # trodden into the wood
        scuffs = np.clip(noise(rng, deep, wide, 60, 70) * noise(rng, deep, wide, 7, 9) * 2.4 - 1.0, 0, 1)[..., None]
        out = out * (1 - chalk * scuffs) + 226 * chalk * scuffs
    FOLDER.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(FOLDER / name, quality=quality, method=6)
    print(name, (FOLDER / name).stat().st_size // 1024, "KB")


planks("wood.webp", 1536, 1248, 24, [212, 176, 128], [160, 114, 70], 7, 78)  # 3.2 m by 2.6 m
planks("planks.webp", 1040, 1536, 26, [232, 217, 192], [196, 172, 138], 12, 62, joints=(0.5,), apart=(-0.2, 0.34), seam=0.62, chalk=0, round_and_round=True)  # 2 m by 3 m
