<a id="readme-top"></a>

<div align="center">

<a href="https://adityasidham.site/fitform"><img src=".github/readme/banner.jpg" alt="FitForm. A voice coach that sees every rep and talks you through it. Patent application 202421099595. Built by Aditya Sidham." width="100%"></a>

<br>

![Patent application](https://img.shields.io/badge/patent%20application-202421099595-7C93FF?style=flat-square&labelColor=0D1424)
![TypeScript](https://img.shields.io/badge/TypeScript-browser-3178C6?style=flat-square&logo=typescript&logoColor=white&labelColor=0D1424)
![three.js](https://img.shields.io/badge/three.js-3D-E9EDEC?style=flat-square&logo=threedotjs&logoColor=white&labelColor=0D1424)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?style=flat-square&logo=google&logoColor=white&labelColor=0D1424)
![Kokoro](https://img.shields.io/badge/Kokoro-TTS-ECE9E1?style=flat-square&labelColor=0D1424)
![Python](https://img.shields.io/badge/Python-prototype-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=0D1424)

**[Try it](https://adityasidham.site/FitformAPP/)** &nbsp;|&nbsp; **[Case study](https://adityasidham.site/fitform)** &nbsp;|&nbsp; **[Run it](#run-it)** &nbsp;|&nbsp; **[How it works](#how-it-works)** &nbsp;|&nbsp; **[Test results](#test-results)** &nbsp;|&nbsp; **[2023 prototype](#the-2023-prototype)** &nbsp;|&nbsp; **[Patent](#patent-application)**

</div>

<br>

**[Try it in your browser](https://adityasidham.site/FitformAPP/).** It's free, needs no account, and your video never leaves your device.

Prop up a laptop or phone, step back, and train. A 3D athlete does what you do. FitForm counts out loud, and when something's off, the joint turns red, a blue body shows you the right way, and the coach tells you what to change.

> **Coach:** Alright, squats. Step back until I can see your feet.<br>
> **Coach:** One... *A little deeper*... Two. *That's the one.*

<p align="center">
  <img src=".github/readme/coach.jpg" alt="The workout screen on a wooden lifting platform. A white 3D athlete stands with a loaded barbell, hips glowing red. Beside it a blue body squats to full depth. Three white referee lights hang above, a huge number 2 fills the left side, and a small camera picture sits in the corner" width="100%">
</p>

<p align="center"><sub>The built-in demo. Red marks what was off in the last rep. Blue shows how deep to go.</sub></p>

- **With or without weight.** One switch changes the room, the exercises, the rest times and the coach's words.
- **A right way that fits you.** The blue body is built from your own pose and proportions, not a stock animation. The view swings to the angle that shows the mistake best.
- **Replay while you rest.** The rep to fix plays in slow motion next to the right one. Drag through it, or look from the front, side or top.
- **Free mode.** Do any exercise. It learns the movement from your first few reps, counts, names the ones it knows, and compares each rep with your best.
- **A camera check before you start.** It ticks off the parts of you it can see and says which way to move. If your legs go out of view later, a squat pauses and tells you, while a shoulder press keeps counting.
- **As much coaching as you want.** Full coaching, numbers only, or silent with the count and corrections on screen.
- **Hands-free between sets.** Hold one hand up for two seconds to start, resume or end your rest.
- **Your workouts, on your device.** Repeat the last one, or delete them all.

| With weight | Without weight |
|---|---|
| Squat, deadlift, shoulder press, curl, bent-over row, lunge, lateral raise | Squat, push-up, lunge, jumping jack, sit-up, glute bridge, plank |

A rep that stops short isn't counted, and the coach says why. It stays quiet when your form is fine or the camera can't see you well. The camera also can't tell what's on your bar, so FitForm uses the weight you set.

**Next:** a physics model that tells you how a small change, such as a wider stance, would shift the load on your joints, then checks that on your next set. It isn't built yet.

## Run it

You need [Node](https://nodejs.org) 22 or newer.

```bash
git clone https://github.com/AdityaSidham/FitformAPP.git
```

```bash
cd FitformAPP/web && npm install
```

```bash
npm run dev
```

Open the address it prints. **Watch a demo** needs no camera.

### Change the voice or the words

The coach's 792 recordings are already made, in the Heart voice from [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), an open speech model. To change them, edit [`voice/lines.json`](voice/lines.json) and record again. That's free too, and runs on your computer with Python 3.11 to 3.13.

```bash
pip install -r voice/requirements.txt
```

```bash
python3 voice/record.py
```

Only changed lines are recorded. The first run downloads two models (about 840 MB). To hear another voice first, add `--try am_michael`.

## How it works

```mermaid
flowchart LR
    C["Camera"] --> P["MediaPipe Pose<br>33 points in 3D"]
    P --> S["Smoothed, levelled,<br>limb lengths held"]
    S --> A["3D athlete<br>(three.js)"]
    S --> R["Rep and form rules,<br>or free mode"]
    R -->|"the mistake"| B["Blue body:<br>your pose, corrected"]
    R -->|"counts and cues"| V["Recorded clips"]
```

Everything runs in the browser. There is no server.

**A body that can't fall apart.** A tracker's points jitter, and its limbs change length from frame to frame. The athlete takes only directions from it and keeps its own bone lengths. Feet stay planted until the picture shows them moving.

**Counting that adapts to you.** For seven common exercises, a small network trained on real workout videos says how far into a rep you are, 15 times a second. A swing counts against the size of your own last few, so tired reps still count. Joint angles are only used to judge how good each rep was.

**Counting without knowing the exercise.** Free mode turns each frame into joint angles and finds the combination that's repeating. A rep counts only if the whole body follows the same path as the ones before, so most fidgeting doesn't.

**The benefit of the doubt.** On a slow machine, the bottom of a fast squat falls between two camera frames. FitForm works out how much further you could have gone in that gap, and doesn't call a rep shallow unless it's sure.

**No waiting for speech.** A cue is useless if it arrives a rep late. So every line is recorded ahead of time, and the ones you hear mid-set are loaded before you start.

**It can't make numbers up.** The talk between sets is put together from recorded sentences, and the numbers come straight from the set. A test checks that every line the coach can say has a recording.

**A second model checks the voice.** Speech models can garble very short lines: one take of "Six." came out as a different word. So a speech recogniser listens to each take while recording, and picks one it hears as written.

## Test results

| What | Result | Tested on |
|---|---|---|
| Coached squats | 8 of 8 reps and no false corrections, three times out of three | One real phone clip, filmed at 45 degrees and played as the camera |
| Coached jumping jacks, within one rep | 80% of sets | 15 labelled workout videos |
| Coached squats, within one rep | 67% of sets | 15 labelled workout videos |
| Coached push-ups, within one rep | 61% of sets | 18 labelled workout videos |
| Coached sit-ups, within one rep | 28% of sets | 18 labelled workout videos |
| Wrong corrections | 3 in 599 squats and jumping jacks | The same videos, checked by eye |
| Free mode, within one rep | 54% of sets | 130 labelled workout videos |
| Free mode, nobody exercising | 5 reps, all at one moment | 24 minutes of simulated walking, stretching and picking things up |
| Coached exercises on a slow machine | 85 of 88 clean sets counted right, one rep corrected by mistake | A scripted figure at 6 frames a second, with a quarter of the frames lost |
| How closely the athlete copies you | Within 3 degrees in a typical frame, within 11 in 19 of 20 | Knees, hips, back and arms in the real clip, against the tracker |
| From the coach's decision to its voice | 42 ms (median) | Headless Chromium on Linux |
| From the camera frame to the voice | About 200 ms (median) | The same machine, which has no graphics card |

**These fell short of the goals,** which were 90%, 75%, 70% and 60% for the coached exercises and 60% for free mode. So push-ups and sit-ups only count for now, with corrections off, and the app says so before you start. Settings were chosen on these same videos, so expect a bit less on new ones. A separate test set waits until the app is finished. The [full results](web/eval/README.md) show every exercise.

**The other eight coached exercises are less tested.** They and most form mistakes have only been tried with a scripted figure, and the app marks them. One camera also has to guess at depth, so expect mistakes when a limb is hidden.

```bash
npm test
```

```bash
npm run eval
```

```bash
npm run e2e
```

The last one plays whole workouts in a real browser. Run `npx playwright install chromium` first. To use your own footage as the camera, see the top of [`web/e2e/run.mjs`](web/e2e/run.mjs).

<p align="right"><a href="#readme-top">Back to top</a></p>

## The 2023 prototype

[`prototype/`](prototype) is where this started, in November 2023: a Streamlit app that counts curls on each arm, shoulder presses and squats. The work became a published Indian patent application with me as a co-applicant.

<p align="center">
  <img src=".github/readme/gallery.jpg" alt="Left: the FitForm Streamlit app with Start and Stop Detection buttons, the live webcam feed and four counters (left bicep 20, right bicep 24, shoulder 11, squat 7). Right: two frames of a shoulder press with the MediaPipe skeleton drawn over the body, at the top and bottom of the movement" width="100%">
</p>

<p align="center"><sub>The prototype app with live counters, and pose tracking through a shoulder press.</sub></p>

```mermaid
flowchart LR
    W["Webcam frame"] --> R["BGR to RGB<br>(OpenCV)"]
    R --> P["MediaPipe Pose<br>33 body landmarks"]
    P --> A["Joint angles<br>from landmark triplets"]
    A --> S["One state machine<br>per exercise"]
    S --> C["Rep counters<br>in Streamlit"]
```

1. **Pose.** MediaPipe Pose finds 33 body landmarks in each frame, at a minimum detection and tracking confidence of 0.5.
2. **Angles.** For each exercise, three landmarks make a joint angle, computed with `arctan2` and folded into 0 to 180 degrees.
3. **State machines.** Each exercise has a "down" and an "up" threshold. A rep only counts on a full cycle, so a movement that stops short of either one doesn't register. This checks range of motion only. It doesn't judge knees, back or tempo.

| Exercise | Angle | Counts a rep when |
|---|---|---|
| Bicep curl, left and right | shoulder, elbow, wrist | the arm opens past 160° and then closes under 30° |
| Shoulder press | hip, shoulder, elbow | the arm drops to 109° or less and then rises past 169° |
| Squat | hip, knee, ankle | the leg bends to 100° or less and then stands back up past 150° |

The later version of FitForm (2024) built on this prototype:

- **Live corrections.** An OpenCV overlay shows the skeleton, stage, angle and counters on the video, so form can be fixed mid-set.
- **Steady under real conditions.** Confidence filtering and temporal smoothing kept it at **25 FPS on a laptop CPU** and cut false rep counts by **30% across 120 annotated clips**, including fast and partly hidden movements. That test was run in 2024, and its clips and script aren't in this repository.
- **Session logs.** Per-exercise counts are collected with Pandas for review after the workout.

The full write-up is in the [case study](https://adityasidham.site/fitform).

To run it, use a computer with a webcam and Python 3.9 to 3.12, from the repository's main folder:

```bash
cd prototype && python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirement.txt
```

```bash
streamlit run Experimentation.py
```

Versions are pinned on purpose. MediaPipe 1.x removed the `mp.solutions` API this prototype uses. `packages.txt` lists the system library OpenCV needs on Debian-based hosts (`libgl1`).

## Patent application

**AI Powered Exercise Tracking and Form Correction System.** Indian patent application **202421099595**, published **17 January 2025**, with Aditya Sidham as a co-applicant. It is a published application, not a granted patent.

## Project structure

```text
FitformAPP/
├── voice/
│   ├── lines.json         everything the coach can say
│   └── record.py          records the lines with Kokoro and checks each one
├── web/
│   ├── src/engine/        body tracking, counting, form rules, corrections, free mode
│   ├── src/scene/         the 3D athlete, bar, rooms and opening
│   ├── src/ui/            the workout builder and screens
│   ├── src/voice/         plays the clips
│   ├── public/voice/      the recorded clips
│   ├── tools/body/        turns two Rocketbox characters into the athletes
│   ├── tools/hands/       shrinks the hand tracker's model to a quarter
│   ├── eval/              how well it counts, and how the rep network is trained
│   ├── tests/             unit tests, with landmarks from a real clip
│   └── e2e/               whole workouts in a real browser
└── prototype/             the 2023 Streamlit app and its tests
```

<p align="right"><a href="#readme-top">Back to top</a></p>

## Credits

Pose tracking is [MediaPipe](https://github.com/google-ai-edge/mediapipe), hands are tracked by RTMPose from [MMPose](https://github.com/open-mmlab/mmpose), shrunk with `web/tools/hands/small.py` and run by [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT), and the voice is [Kokoro](https://github.com/hexgrad/kokoro) (all three models Apache 2.0). The recordings are checked with NVIDIA's [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (CC BY 4.0), run by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache 2.0). The test landmarks come from a squat clip in [phone2humanoid](https://github.com/samuelogundipe/phone2humanoid) (MIT). The 3D is drawn with [three.js](https://github.com/mrdoob/three.js) (MIT), and the athletes are characters from Microsoft's [Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) library (MIT, [licence](web/public/body/LICENSE.txt)) in FitForm's kit. Free mode was tested on [RepCount](https://arxiv.org/abs/2204.01018). Type is [Anybody](https://github.com/Etcetera-Type-Co/Anybody) and [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) (OFL).

## Author

**Aditya Sidham**, applied AI, iOS and backend engineer in Los Angeles.

[![Website](https://img.shields.io/badge/adityasidham.site-7C93FF?style=for-the-badge&labelColor=0D1424)](https://adityasidham.site)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adityasidham/)
[![GitHub](https://img.shields.io/badge/More%20projects-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AdityaSidham)
