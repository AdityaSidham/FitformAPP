<a id="readme-top"></a>

<div align="center">

<a href="https://adityasidham.site/fitform"><img src=".github/readme/banner.jpg" alt="FitForm. A voice coach that sees every rep and talks you through it. Patent application 202421099595. Built by Aditya Sidham." width="100%"></a>

<br>

![Patent application](https://img.shields.io/badge/patent%20application-202421099595-7C93FF?style=flat-square&labelColor=0D1424)
![TypeScript](https://img.shields.io/badge/TypeScript-browser-3178C6?style=flat-square&logo=typescript&logoColor=white&labelColor=0D1424)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?style=flat-square&logo=google&logoColor=white&labelColor=0D1424)
![Gemini](https://img.shields.io/badge/Gemini%203.8-TTS-8E75F0?style=flat-square&logo=googlegemini&logoColor=white&labelColor=0D1424)
![Python](https://img.shields.io/badge/Python-prototype-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=0D1424)

**[Case study](https://adityasidham.site/fitform)** &nbsp;|&nbsp; **[Run it](#run-it)** &nbsp;|&nbsp; **[How it works](#how-it-works)** &nbsp;|&nbsp; **[Test results](#test-results)** &nbsp;|&nbsp; **[2023 prototype](#the-2023-prototype)** &nbsp;|&nbsp; **[Patent](#patent-application)**

</div>

<br>

Prop up a laptop or phone, step back, and train. FitForm watches through the camera, counts your reps, and talks to you while you lift.

> **Coach:** Let's start with your squats. Step back until I can see your feet.<br>
> **Coach:** One... *Little deeper*... Two. There it is... Three. Last one. Drive!<br>
> **Coach, while you rest:** A few of those stopped high. Next set, sit down until your thighs are level.

<p align="center">
  <img src=".github/readme/coach.jpg" alt="The workout screen in the middle of a half squat. A huge number 2 is filled about two thirds of the way up. Under it are the words Little deeper. On the right, a drawn lifter with a barbell, hips and knees lit up in amber" width="100%">
</p>

<p align="center"><sub>The built-in demo. The number fills as you near full depth, and turns solid only when the rep counts.</sub></p>

It coaches squats, shoulder presses and curls. A rep that stops short isn't counted, and the coach always says why. Other form cues come at most every second rep. It stays quiet when your form is fine or the camera can't see you well.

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

Open the address it prints. **Watch a demo** needs no camera. **Start with my camera** runs the workout you set up on the right.

This works without any key. Until you record the coach's voice, your browser's built-in voice reads the lines.

### Give it a real voice

The voice is [Gemini 3.8 TTS](https://ai.google.dev/gemini-api/docs/speech-generation). Get a key from [Google AI Studio](https://aistudio.google.com/apikey), copy `web/.env.example` to `web/.env.local` and put the key in it. Git ignores that file.

Then record the 97 short lines, from the repository's main folder. You need [ffmpeg](https://ffmpeg.org).

```bash
python3 voice/record.py
```

To change what the coach says, or its voice or mood, edit [`voice/lines.json`](voice/lines.json) and run it again. Only the changed lines are recorded. To hear a voice first, add `--try Kore`.

With the key in place, the coach also makes up a fresh line about each set while you rest.

## How it works

```mermaid
flowchart LR
    C["Camera"] --> P["MediaPipe Pose<br>33 points in 3D"]
    P --> R["Rep and form rules"]
    R -->|"counts and cues"| I["Recorded clips"]
    R -->|"numbers from the set"| S["Server: Gemini words a line,<br>every number is checked"]
    S --> T["Gemini speaks it,<br>streamed"]
```

**Two ways of speaking.** A cue is useless if it arrives a rep late, and a speech model takes a moment to start. So counts and cues are recorded ahead of time and already loaded. Rest is long enough for a new line about the set you just did.

**It can't make numbers up.** The server compares every number in a new line with what was measured. If one doesn't match, or the line makes a health claim, you hear a line built from the facts instead. If the server is down, you hear a recorded one.

**3D angles, not flat ones.** In a squat filmed at 45 degrees, the two knees should bend about the same. In the flat picture they read 21 degrees apart at the bottom. With the 3D points it was 4 (median of 125 frames).

**Your video stays on your device.** The pose model runs in the browser. Only the set's numbers go to the server, and only with live coaching on.

## Test results

| What | Result | Tested on |
|---|---|---|
| Reps counted in a real phone clip | 8 of 8, no false cues | One bodyweight squat set, filmed at 45 degrees, played as the camera |
| From the coach's decision to its voice | 42 ms (median) | Headless Chromium on Linux, tones in place of speech |
| From the camera frame to the voice | about 200 ms (median) | The same machine, with no graphics card, at 6 frames a second |

One clip is a check that it works, not a measure of accuracy. Presses, curls and most form cues have only been tested with the drawn lifter so far.

```bash
npm test
```

```bash
npm run e2e
```

The second one plays whole workouts in a real browser. Run `npx playwright install chromium` first. To use your own footage as the camera, see the top of [`web/e2e/run.mjs`](web/e2e/run.mjs).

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
│   └── record.py          turns the lines into clips with Gemini TTS
├── web/
│   ├── src/engine/        rep counting, form faults, cues, workout flow
│   ├── src/voice/         plays clips, streams and the fallback voice
│   ├── server/            the live line: facts, Gemini, number check
│   ├── tests/             unit tests, with landmarks from a real clip
│   └── e2e/               whole workouts in a real browser
└── prototype/             the 2023 Streamlit app and its tests
```

<p align="right"><a href="#readme-top">Back to top</a></p>

## Credits

Pose tracking is [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0). The test landmarks come from a squat clip in [phone2humanoid](https://github.com/samuelogundipe/phone2humanoid) (MIT). Type is [Archivo](https://github.com/Omnibus-Type/Archivo) and [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) (OFL).

## Author

**Aditya Sidham**, applied AI, iOS and backend engineer in Los Angeles.

[![Website](https://img.shields.io/badge/adityasidham.site-7C93FF?style=for-the-badge&labelColor=0D1424)](https://adityasidham.site)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adityasidham/)
[![GitHub](https://img.shields.io/badge/More%20projects-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AdityaSidham)
