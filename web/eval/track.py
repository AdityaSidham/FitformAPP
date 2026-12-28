"""Turns filmed sets into body positions for `npm run eval`. Only the positions are kept, never the pictures.

    pip install mediapipe opencv-python-headless
    python3 eval/track.py labels.csv folder-of-videos folder-for-results

labels.csv has a line for each video: file,action,count
Run `npm run assets` first. It downloads the same body tracker the site uses.
"""
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "public/pose/pose_landmarker_full.task"
FPS = 15  # about what a phone manages
SIZE = 640  # longest side, in pixels


def track(job):
    video, action, count, out = job
    if out.with_suffix(".json").exists():
        return f"{out.name}: done before"
    import cv2
    import mediapipe as mp
    import numpy as np

    cv2.setNumThreads(1)
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO)
    film = cv2.VideoCapture(str(video))
    fps, rows, k, due, size = film.get(cv2.CAP_PROP_FPS) or 30, [], 0, 0.0, None
    with vision.PoseLandmarker.create_from_options(options) as tracker:
        while film.grab():
            now, k = k / fps, k + 1
            if now + 1e-6 < due:
                continue
            due = max(due + 1 / FPS, now)
            ok, frame = film.retrieve()
            if not ok:
                continue
            shrink = SIZE / max(frame.shape[:2])
            if shrink < 1:
                frame = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            size = [w, h]
            seen = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(now * 1000))
            if seen.pose_landmarks:
                world = [v for p in seen.pose_world_landmarks[0] for v in (p.x, p.y, p.z, p.visibility)]
                image = [v for p in seen.pose_landmarks[0] for v in (p.x * w, p.y * h, p.z * w)]
            else:
                world, image = [np.nan] * 132, [np.nan] * 99
            rows.append([now, *world, *image])
    if not rows:
        return f"{out.name}: could not be read"
    np.array(rows, "<f4").tofile(out.with_suffix(".bin"))
    out.with_suffix(".json").write_text(json.dumps({"action": action, "count": count, "size": size}))
    return f"{out.name}: {len(rows)} frames, {action}, {count} reps"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    labels, videos, out = map(Path, sys.argv[1:])
    if not MODEL.exists():
        sys.exit("The body tracker is missing. Run `npm run assets` first.")
    out.mkdir(parents=True, exist_ok=True)
    with labels.open(newline="") as f:
        jobs = [(videos / r["file"], r["action"], int(r["count"]), out / Path(r["file"]).stem) for r in csv.DictReader(f)]
    with Pool(max(1, (os.cpu_count() or 2) - 1), maxtasksperchild=12) as pool:
        for line in pool.imap_unordered(track, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
