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

SIZE = 1024
GREEN, DEEP, CHARCOAL, CHALK = ((0x25, 0x66, 0x42), (0x17, 0x2F, 0x25), (0x2B, 0x31, 0x36), (0xE4, 0xE8, 0xE6))
OUT = Path(__file__).resolve().parents[2] / "public/body"


def tga(path):
    b = path.read_bytes()
    w, h, d = b[12] + b[13] * 256, b[14] + b[15] * 256, b[16] // 8
    a = np.frombuffer(b, np.uint8, w * h * d, 18 + b[0]).reshape(h, w, d)[..., :3]
    return cv2.resize(a if b[17] & 32 else a[::-1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def soft(mask, by=1.2):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), by)[..., None]


def area(x0, y0, x1, y1):
    """A box, as shares of the picture."""
    m = np.zeros((SIZE, SIZE), bool)
    m[int(y0 * SIZE) : int(y1 * SIZE), int(x0 * SIZE) : int(x1 * SIZE)] = True
    return m


def dye(img, mask, colour, contrast=1.0, smooth=0.0, bright=1.7):
    """Gives cloth a new colour and keeps its folds."""
    grey = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if smooth:
        grey = cv2.GaussianBlur(grey, (0, 0), smooth)
    inside = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    usual = np.median(grey[inside if inside.any() else mask])
    fold = np.clip(1 + (grey / max(usual, 1) - 1) * contrast, 0.35, bright)[..., None]
    k = soft(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
    return img * (1 - k) + np.clip(np.array(colour[::-1], np.float32) * fold, 0, 255) * k


def hsv(img):
    h = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV)
    return h[..., 0].astype(int), h[..., 1].astype(int), h[..., 2].astype(int)


def man(body, head, normal):
    h, s, v = hsv(body)
    blue = (h > 100) & (h < 125) & (s > 110) & area(0.3, 0, 0.7, 0.87)
    panel = blue & (cv2.GaussianBlur(v.astype(np.float32), (0, 0), 2.5) < 98)
    shorts = area(0, 0, 0.32, 0.19) | area(0.68, 0, 1, 0.19)
    shorts &= s < 70
    red = (area(0.225, 0.865, 0.375, 0.97) | area(0.625, 0.865, 0.775, 0.97)) & ((h < 12) | (h > 168)) & (s > 90) & (v > 40)
    out = body.astype(np.float32)
    out = dye(out, blue & ~panel, GREEN, 0.9)
    out = dye(out, panel, DEEP, 0.9)
    out = dye(out, shorts & (v > 8), CHARCOAL, 1.5)
    # The cloth's edge is darker than skin and lighter than black: keep it as it is.
    return dye(out, red, GREEN, 0.7), head.astype(np.float32), normal


def woman(body, head, normal):
    h, s, v = hsv(body)
    tee = (h > 55) & (h < 85) & (s > 50) & area(0.27, 0, 0.73, 0.9)
    trim = (s < 45) & (v > 60) & area(0.26, 0, 0.74, 0.83)
    jeans = (area(0, 0.54, 0.335, 1) | area(0.665, 0.54, 1, 1)) & (v > 12)
    band = (h > 140) & (h < 176) & (s > 70) & (area(0.9, 0.3, 1, 0.5))
    shoe = (area(0.13, 0, 0.34, 0.3) | area(0.66, 0, 0.87, 0.3)) & (v > 12)
    skin = (h < 14) & (s > 60) & (v > 150) & (area(0, 0, 0.19, 0.27) | area(0.81, 0, 1, 0.27))
    out = cv2.inpaint(body, cv2.dilate(band.astype(np.uint8), np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA).astype(np.float32)
    out = dye(out, tee, GREEN, 0.9)
    under_sleeve = area(0.302, 0.24, 0.352, 0.316) | area(0.648, 0.24, 0.698, 0.316)
    out = dye(out, trim & ~under_sleeve, CHALK, 0.8, 0, 1.03)
    out = dye(out, jeans, CHARCOAL, 0.55, 3)
    # A sports layer closes the neckline.
    under = area(0.42, 0.42, 0.58, 0.55) & (h < 25) & (s > 60) & (v > 40)
    out = dye(out, cv2.morphologyEx(under.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0, DEEP, 0.3, 3, 1.2)
    sole = shoe & (v < 80)
    out = dye(out, shoe & ~skin & ~sole, CHALK, 0.35, 1, 1.03)
    out = dye(out, sole & ~skin, (0xB9, 0xC0, 0xBE), 0.4, 2, 1.05)
    out = dye(out, under_sleeve, GREEN, 0)
    # Tights have no pockets or seams.
    flat = soft(jeans, 2) * 0.72
    normal = normal * (1 - flat) + np.array([255, 128, 128], np.float32) * flat
    # No necklace in training.
    base = cv2.medianBlur(head, 21)
    chain = (np.abs(head.astype(int) - base.astype(int)).max(-1) > 16) & (area(0, 0.53, 0.76, 0.8) | area(0.74, 0.53, 1, 0.65)) & (hsv(base)[2] > 120)
    head = cv2.inpaint(head, cv2.dilate(chain.astype(np.uint8), np.ones((5, 5), np.uint8)), 4, cv2.INPAINT_TELEA).astype(np.float32)
    top = area(0.2, 0.7, 0.79, 0.86) & (hsv(head)[2] > 60) & ~area(0.5, 0.77, 0.79, 0.86) | area(0.5, 0.7, 0.74, 0.8) | area(0.45, 0.77, 0.525, 0.86) | area(0.52, 0.79, 0.54, 0.82)
    return out, dye(head, top, DEEP, 0.3, 3, 1.2), normal


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    for build, folder, code, paint in (("man", "Sports_Male_04", "m026", man), ("woman", "Female_Adult_17", "f006", woman)):
        read = lambda part, kind: tga(src / folder / "tex" / f"{code}_{part}_{kind}.tga")
        body, head, normal = paint(read("body", "color"), read("head", "color"), read("body", "normal").astype(np.float32))
        colour = np.concatenate([body, head], 1)
        bumps = np.concatenate([normal, read("head", "normal").astype(np.float32)], 1)
        shine = np.concatenate([read("body", "specular"), read("head", "specular")], 1).max(-1).astype(np.float32) / 255
        rough = np.clip(0.8 - 0.55 * shine, 0.3, 0.9) * 255
        for name, img, quality in (("skin", colour, 82), ("bumps", bumps, 80), ("rough", cv2.resize(np.dstack([rough] * 3), (SIZE, SIZE // 2), interpolation=cv2.INTER_AREA), 70)):
            file = OUT / f"{build}-{name}.webp"
            cv2.imwrite(str(file), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, quality])
            print(f"{file.name}: {file.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
