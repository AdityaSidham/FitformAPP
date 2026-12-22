"""Rep rules for the prototype. Pure functions, so they can be tested without a camera."""
import math

# `ready` arms a rep and `done` counts it. A squat needs both ends: bend past `deep`, then stand back up.
CURL = {"ready": 160, "done": 30}
PRESS = {"ready": 109, "done": 169}
SQUAT = {"stand": 150, "deep": 100}


def calculate_angle(a, b, c):
    """Angle at b in degrees (0 to 180), from three (x, y) points in pixels."""
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = abs(math.degrees(radians))
    return 360 - angle if angle > 180 else angle


def step_curl(stage, reps, angle):
    if angle > CURL["ready"]:
        return "down", reps
    if angle < CURL["done"] and stage == "down":
        return "up", reps + 1
    return stage, reps


def step_press(stage, reps, angle):
    if angle <= PRESS["ready"]:
        return "down", reps
    if angle > PRESS["done"] and stage == "down":
        return "up", reps + 1
    return stage, reps


def step_squat(stage, reps, angle):
    """Counts on the way up, and only after reaching depth. A squat that stops at 129 degrees is not a rep."""
    if angle < SQUAT["deep"]:
        return "deep", reps
    if angle > SQUAT["stand"]:
        return "up", reps + 1 if stage == "deep" else reps
    return stage, reps
