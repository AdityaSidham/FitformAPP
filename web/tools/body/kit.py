"""Paints the athletes' skin and FitForm's kit from the Rocketbox pictures (MIT licence).

    pip install opencv-python-headless numpy
    python3 tools/body/kit.py folder-of-downloads

The folder needs Sports_Male_04/tex and Female_Adult_17/tex with the _color, _normal and _specular .tga files.
Each result has the body on the left and the head on the right, matching the .glb files that rocketbox.mjs writes.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 2048
BIG = SIZE // 1024  # the amounts below were chosen on pictures of 1024
GREEN, DEEP, CHARCOAL, CHALK = ((0x23, 0x62, 0x40), (0x17, 0x2F, 0x25), (0x2B, 0x31, 0x36), (0xE4, 0xE8, 0xE6))
OUT = Path(__file__).resolve().parents[2] / "public/body"


def tga(path):
    b = path.read_bytes()
    w, h, d = b[12] + b[13] * 256, b[14] + b[15] * 256, b[16] // 8
    a = np.frombuffer(b, np.uint8, w * h * d, 18 + b[0]).reshape(h, w, d)[..., :3]
    return cv2.resize(a if b[17] & 32 else a[::-1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def soft(mask, by=1.2):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), by * BIG)[..., None]


def grow(mask, by):
    return cv2.dilate(mask.astype(np.uint8), np.ones((by * BIG + 1,) * 2, np.uint8)) > 0


def close(mask, by):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((by * BIG + 1,) * 2, np.uint8)) > 0


def area(x0, y0, x1, y1):
    """A box, as shares of the picture."""
    m = np.zeros((SIZE, SIZE), bool)
    m[int(y0 * SIZE) : int(y1 * SIZE), int(x0 * SIZE) : int(x1 * SIZE)] = True
    return m


def dye(img, mask, colour, contrast=1.0, smooth=0.0, bright=1.7):
    """Gives cloth a new colour and keeps its folds."""
    grey = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if smooth:
        grey = cv2.GaussianBlur(grey, (0, 0), smooth * BIG)
    inside = cv2.erode(mask.astype(np.uint8), np.ones((2 * BIG + 1,) * 2, np.uint8)) > 0
    usual = np.median(grey[inside if inside.any() else mask])
    fold = np.clip(1 + (grey / max(usual, 1) - 1) * contrast, 0.35, bright)[..., None]
    k = soft(grow(mask, 2))
    return img * (1 - k) + np.clip(np.array(colour[::-1], np.float32) * fold, 0, 255) * k


def spread(img, good):
    """Fills everything else with the nearest good colour."""
    _, near = cv2.distanceTransformWithLabels((~good).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    at = np.zeros(near.max() + 1, int)
    at[near[good]] = np.flatnonzero(good)
    return img.reshape(-1, 3)[at[near]]


def hem(before, after, cloth, reach=5):
    """A clean edge where cloth meets skin, without the photograph's pale or dark outline."""
    smooth = soft(cloth, 2.5)[..., 0] > 0.5
    inner, outer = spread(after, cv2.erode(cloth.astype(np.uint8), np.ones((3 * BIG + 1,) * 2, np.uint8)) > 0), spread(before, ~grow(cloth, 2 * reach))
    k, edge = soft(smooth, 0.6), soft(grow(cloth, 2 * reach) & ~(cv2.erode(cloth.astype(np.uint8), np.ones((3 * BIG + 1,) * 2, np.uint8)) > 0), 1)
    return after * (1 - edge) + (outer * (1 - k) + inner * k) * edge


def hsv(img):
    h = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV)
    return h[..., 0].astype(int), h[..., 1].astype(int), h[..., 2].astype(int)


def level(normal, where, by=1.0):
    """Takes the bumps out of part of the picture. The file's order is blue, green, red."""
    flat = soft(where, 2) * by
    return normal * (1 - flat) + np.array([255, 128, 128], np.float32) * flat


def deepen(normal, where, by):
    """Makes folds deeper, so light draws them and the paint doesn't have to."""
    k = 1 + soft(where, 2)[..., 0] * (by - 1)
    x, y = (normal[..., 2] - 128) / 127 * k, (normal[..., 1] - 128) / 127 * k
    z = np.clip(normal[..., 0] / 127.5 - 1, 0.05, 1)
    long = np.sqrt(x * x + y * y + z * z)
    return np.dstack([(z / long + 1) * 127.5, y / long * 127 + 128, x / long * 127 + 128])


def calm(img, skin):
    """A little less orange than the photographs."""
    grey = img.mean(-1, keepdims=True)
    return img + (grey - img) * 0.14 * soft(skin, 2)


def skin_of(img):
    """Skin is warm and smooth. Hair is warm too, but its strands make it busy."""
    h, s, v = hsv(img)
    grey = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    busy = cv2.GaussianBlur(np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 1.5 * BIG)), (0, 0), 6 * BIG)
    m = ((h < 20) | (h > 165)) & (s > 35) & (v > 85) & (busy < 5.5)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5 * BIG,) * 2, np.uint8))
    return close(m, 14)


def man(body, head, normal, head_normal):
    h, s, v = hsv(body)
    vest = close((h > 100) & (h < 125) & (s > 90) & area(0.3, 0, 0.7, 0.87), 6)
    dark = vest & (cv2.GaussianBlur(v.astype(np.float32), (0, 0), 2.5 * BIG) < 98)
    collar = dark & area(0.42, 0.4, 0.58, 0.54)
    panel = dark & ~collar
    shorts = area(0, 0, 0.32, 0.19) | area(0.68, 0, 1, 0.19)
    shorts &= s < 70
    red = (area(0.245, 0.865, 0.355, 0.97) | area(0.645, 0.865, 0.755, 0.97)) & ((h < 12) | (h > 168)) & (s > 90) & (v > 40)
    out = body.astype(np.float32)
    # Each part is dyed on its own, because the darker panel would keep its shade. The seam between them stays.
    out = dye(out, vest & ~dark, GREEN, 0.4, 0, 1.12)
    out = dye(out, panel, GREEN, 0.4, 0, 1.12)
    out = hem(body.astype(np.float32), out, vest)
    out = dye(out, collar, DEEP, 0.5)
    out = dye(out, shorts & (v > 8), CHARCOAL, 0.9)
    out = dye(out, red, GREEN, 0.7)
    cloth = vest | (shorts & (v > 8))
    skin = skin_of(body) & ~cloth & ~area(0.2, 0.84, 0.4, 1) & ~area(0.6, 0.84, 0.8, 1)
    on_head = skin_of(head)
    return calm(out, skin), calm(head.astype(np.float32), on_head), deepen(normal, cloth, 1.5), head_normal, skin, cloth, on_head


def woman(body, head, normal, head_normal):
    h, s, v = hsv(body)
    tee = (h > 55) & (h < 85) & (s > 50) & area(0.27, 0, 0.73, 0.9)
    trim = (s < 45) & (v > 60) & area(0.26, 0, 0.74, 0.83)
    trim = close(trim, 4)
    trim = (soft(trim, 5)[..., 0] > 0.5) & grow(trim, 6)  # an even edge
    jeans = (area(0, 0.54, 0.335, 1) | area(0.665, 0.54, 1, 1)) & (v > 12)
    band = (h > 140) & (h < 176) & (s > 70) & (area(0.9, 0.3, 1, 0.5))
    shoe = (area(0.13, 0, 0.334, 0.291) | area(0.666, 0, 0.87, 0.291)) & (v > 12) & ~area(0.293, 0.234, 0.707, 0.4) & ~tee
    trim &= ~shoe
    bare = (h < 14) & (s > 60) & (v > 150) & (area(0, 0, 0.19, 0.27) | area(0.81, 0, 1, 0.27))
    out = cv2.inpaint(body, grow(band, 8).astype(np.uint8), 5 * BIG, cv2.INPAINT_TELEA).astype(np.float32)
    out = dye(out, tee, GREEN, 0.4, 0, 1.15)
    under_sleeve = area(0.302, 0.24, 0.352, 0.316) | area(0.648, 0.24, 0.698, 0.316)
    out = dye(out, trim & ~under_sleeve, DEEP, 0.5, 0, 1.1)
    out = dye(out, jeans, CHARCOAL, 0.4, 3)
    # A sports layer closes the neckline.
    under = close(area(0.42, 0.42, 0.58, 0.55) & (h < 25) & (s > 60) & (v > 40), 22)
    out = dye(out, under, DEEP, 0.3, 3, 1.2)
    sole = shoe & (v < 80)
    out = dye(out, shoe & ~bare & ~sole, CHALK, 0.35, 1, 1.03)
    out = dye(out, sole & ~bare, (0xB9, 0xC0, 0xBE), 0.4, 2, 1.05)
    out = dye(out, under_sleeve, GREEN, 0)
    # Tights have no pockets or seams.
    normal = level(deepen(normal, tee, 1.5), jeans, 0.72)
    # No necklace in training, not even its bumps.
    base = cv2.medianBlur(head, 20 * BIG + 1)
    chain = (np.abs(head.astype(int) - base.astype(int)).max(-1) > 16) & (area(0, 0.53, 0.76, 0.8) | area(0.74, 0.53, 1, 0.65)) & (hsv(base)[2] > 120)
    head_normal = level(head_normal, area(0.2, 0.66, 0.79, 0.86) | grow(chain, 10))
    head = cv2.inpaint(head, grow(chain, 4).astype(np.uint8), 4 * BIG, cv2.INPAINT_TELEA)
    top = area(0.2, 0.7, 0.79, 0.86) & (hsv(head)[2] > 60) & ~area(0.5, 0.77, 0.79, 0.86) | area(0.5, 0.7, 0.74, 0.8) | area(0.45, 0.77, 0.525, 0.86) | area(0.52, 0.79, 0.54, 0.82)
    cloth = tee | trim | jeans | under
    skin, on_head = skin_of(body) & ~cloth & ~(shoe & ~bare), skin_of(head) & ~top
    return calm(out, skin), dye(calm(head.astype(np.float32), on_head), top, DEEP, 0.1, 6, 1.2), normal, head_normal, skin, cloth, on_head


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    for build, folder, code, paint in (("man", "Sports_Male_04", "m026", man), ("woman", "Female_Adult_17", "f006", woman)):
        read = lambda part, kind: tga(src / folder / "tex" / f"{code}_{part}_{kind}.tga")
        body, head, normal, head_normal, skin, cloth, on_head = paint(read("body", "color"), read("head", "color"), read("body", "normal").astype(np.float32), read("head", "normal").astype(np.float32))
        colour = np.concatenate([body, head], 1)
        bumps = np.concatenate([normal, head_normal], 1)
        shine = np.concatenate([read("body", "specular"), read("head", "specular")], 1).max(-1).astype(np.float32) / 255
        rough = np.clip(0.8 - 0.55 * shine, 0.3, 0.9)
        # Cloth has no shine of its own, and the photographs' necklace would show in it.
        dull = np.concatenate([cloth, np.zeros_like(cloth) if build == "man" else area(0, 0.62, 0.8, 0.86)], 1)
        rough = rough + (0.82 - rough) * soft(dull, 1)[..., 0]
        # Eyes are wet.
        y, x = np.mgrid[0:SIZE, 0 : 2 * SIZE] / SIZE
        rough = np.where(np.hypot(x - 1.263, y - 0.932) < 0.055, 0.12, rough)
        # Three things in one picture: how skin-like (red), how rough (green) and how cloth-like (blue).
        none = np.zeros_like(skin)
        kind = np.dstack([soft(np.concatenate([cloth, none], 1), 1), rough[..., None], soft(np.concatenate([skin, on_head], 1), 3)]) * 255
        for name, img, quality in (("skin", colour, 80), ("bumps", bumps, 74), ("rough", cv2.resize(kind, (SIZE, SIZE // 2), interpolation=cv2.INTER_AREA), 78)):
            file = OUT / f"{build}-{name}.webp"
            cv2.imwrite(str(file), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, quality])
            print(f"{file.name}: {file.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
