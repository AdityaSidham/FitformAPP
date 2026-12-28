"""Turns filmed sets into pictures of darker rooms, and of the same rooms with nobody in them, for `npm run eval:light`.

    pip install mediapipe opencv-python-headless
    python3 eval/dark.py folder-of-videos folder-for-pictures

Each video becomes four seconds of pictures, 15 a second, in five versions:
    light       as filmed
    dim         a twentieth of the light
    dark        a seventieth of the light
    empty       as filmed, with the person painted out
    empty-dark  the same with a seventieth of the light
Darkness is added the way a webcam would see it: fewer photons, so more grain, then more gain to make up for it.
Run `npm run assets` first. It downloads the body tracker, which also finds the outline of the person to paint out.
"""
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "public/pose/pose_landmarker_full.task"
FPS, SIZE, START, COUNT = 15, 640, 2.0, 60  # pictures a second, longest side, seconds to skip, pictures to keep
DIM, DARK = 0.05, 0.015


def shoot(picture, light, rng):
    """What a small webcam makes of a room with this share of the light."""
    import cv2
    import numpy as np

    full, noise, most = 900, 0.0035, 6  # electrons a pixel can hold, noise of reading it out, and the most gain a webcam adds
    real = np.clip((picture.astype(np.float32) / 255) ** 2.2 * light, 0, 1)
    caught = rng.poisson(real * full).astype(np.float32) / full + rng.normal(0, noise, real.shape).astype(np.float32)
    gain = min(most, 0.18 / max(1e-4, float(np.clip(caught, 0, None).mean())))
    out = (np.clip(caught * gain, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (0, 0), 0.8)


def without(picture, person):
    """The same room with the person painted over from what's around them."""
    import cv2
    import numpy as np

    h, w = picture.shape[:2]
    hole = cv2.dilate((person > 0.25).astype(np.uint8), np.ones((41, 41), np.uint8)) * 255
    small = (w // 2, h // 2)
    filled = cv2.inpaint(cv2.resize(picture, small), cv2.resize(hole, small, interpolation=cv2.INTER_NEAREST), 5, cv2.INPAINT_TELEA)
    return np.where(hole[..., None] > 0, cv2.resize(filled, (w, h)), picture)


def make(job):
    video, out = job
    if (out / "empty-dark" / f"{COUNT - 1:03}.jpg").exists():
        return f"{out.name}: done before"
    import cv2
    import mediapipe as mp
    import numpy as np

    cv2.setNumThreads(1)
    vision, rng = mp.tasks.vision, np.random.default_rng(zlib.crc32(out.name.encode()))
    options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO, output_segmentation_masks=True)
    film = cv2.VideoCapture(str(video))
    fps, frames, k, due = film.get(cv2.CAP_PROP_FPS) or 30, [], 0, START
    while len(frames) < COUNT and film.grab():
        now, k = k / fps, k + 1
        if now + 1e-6 < due:
            continue
        due += 1 / FPS
        ok, frame = film.retrieve()
        if not ok:
            continue
        shrink = SIZE / max(frame.shape[:2])
        frames.append(cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) if shrink < 1 else frame)
    if len(frames) < COUNT:
        return f"{out.name}: too short"
    masks = []
    with vision.PoseLandmarker.create_from_options(options) as tracker:
        for i, frame in enumerate(frames):
            seen = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(i * 1000 / FPS))
            masks.append(np.squeeze(seen.segmentation_masks[0].numpy_view()).copy() if seen.segmentation_masks else None)
    everywhere = np.max([m for m in masks if m is not None], axis=0)  # wherever the person goes in these four seconds
    ways = {
        "light": lambda f: f, "dim": lambda f: shoot(f, DIM, rng), "dark": lambda f: shoot(f, DARK, rng),
        "empty": lambda f: without(f, everywhere), "empty-dark": lambda f: shoot(without(f, everywhere), DARK, rng),
    }
    for name, way in ways.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            cv2.imwrite(str(out / name / f"{i:03}.jpg"), way(frame), [1, 92 if name in ("light", "empty") else 75])
    return f"{out.name}: done"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    videos, out = map(Path, sys.argv[1:])
    if not MODEL.exists():
        sys.exit("The body tracker is missing. Run `npm run assets` first.")
    jobs = [(v, out / v.stem) for v in sorted(videos.iterdir()) if v.suffix.lower() in (".mp4", ".mov", ".webm", ".avi", ".mkv")]
    with Pool(max(1, (os.cpu_count() or 2) - 1), maxtasksperchild=4) as pool:
        for line in pool.imap_unordered(make, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
