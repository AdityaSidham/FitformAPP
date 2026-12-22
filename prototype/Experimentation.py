"""The first FitForm prototype: a Streamlit rep counter for curls, presses and squats.

Kept for reference. The voice coach in ../web replaces it.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import streamlit as st

from rules import calculate_angle, step_curl, step_press, step_squat

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
P = mp_pose.PoseLandmark
MIN_VISIBILITY = 0.5


def joint_angle(landmarks, joints, width, height):
    """The angle at the middle joint, or None when the camera can't see all three."""
    points = [landmarks[j.value] for j in joints]
    if min(p.visibility for p in points) < MIN_VISIBILITY:
        return None
    return calculate_angle(*[(p.x * width, p.y * height) for p in points])


# Each counter: label, joints, rule. Every angle uses joints from one side of the body.
COUNTERS = {
    "left_curl": ("Left Bicep Counter", (P.LEFT_SHOULDER, P.LEFT_ELBOW, P.LEFT_WRIST), step_curl),
    "right_curl": ("Right Bicep Counter", (P.RIGHT_SHOULDER, P.RIGHT_ELBOW, P.RIGHT_WRIST), step_curl),
    "press": ("Shoulder Counter", (P.RIGHT_HIP, P.RIGHT_SHOULDER, P.RIGHT_ELBOW), step_press),
    "squat": ("Squat Counter", (P.LEFT_HIP, P.LEFT_KNEE, P.LEFT_ANKLE), step_squat),
}


def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("No camera found. Connect a webcam and allow camera access, then press Start Detection again.")
        return
    video = st.empty()
    texts = {name: st.empty() for name in COUNTERS}
    state = {name: (None, 0) for name in COUNTERS}
    try:
        with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    st.warning("The camera stopped sending pictures.")
                    break
                height, width = frame.shape[:2]
                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    for name, (_, joints, step) in COUNTERS.items():
                        angle = joint_angle(landmarks, joints, width, height)
                        if angle is not None:
                            state[name] = step(*state[name], angle)
                    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                video.image(frame, channels="BGR", use_container_width=True)
                for name, (label, _, _) in COUNTERS.items():
                    texts[name].write(f"{label}: {state[name][1]}")
    finally:
        cap.release()  # also runs when Stop Detection makes Streamlit rerun the script


st.title("Fit Form App")
start = st.button("Start Detection")
st.button("Stop Detection")
st.image(str(Path(__file__).with_name("Fitform.png")))
if start:
    run()
