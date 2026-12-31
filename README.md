<a id="readme-top"></a>

<div align="center">

<a href="https://adityasidham.github.io/FitformAPP/"><img src=".github/readme/banner.jpg" alt="FitForm. A voice coach that sees every rep and talks you through it. Patent application 202421099595. Built by Aditya Sidham. A 3D athlete stands with a loaded barbell, hips red, beside a blue body in the right position" width="100%"></a>

<br>

![Patent application](https://img.shields.io/badge/patent%20application-202421099595-7C93FF?style=flat-square&labelColor=0D1424)
![TypeScript](https://img.shields.io/badge/TypeScript-browser-3178C6?style=flat-square&logo=typescript&logoColor=white&labelColor=0D1424)
![three.js](https://img.shields.io/badge/three.js-3D-E9EDEC?style=flat-square&logo=threedotjs&logoColor=white&labelColor=0D1424)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?style=flat-square&logo=google&logoColor=white&labelColor=0D1424)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-hands-8A9BA8?style=flat-square&logo=onnx&logoColor=white&labelColor=0D1424)
![JAX](https://img.shields.io/badge/JAX-rep%20network-F5B91A?style=flat-square&labelColor=0D1424)
![Kokoro](https://img.shields.io/badge/Kokoro-TTS-ECE9E1?style=flat-square&labelColor=0D1424)
![Python](https://img.shields.io/badge/Python-prototype-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=0D1424)

**[Try it](https://adityasidham.github.io/FitformAPP/)** &nbsp;|&nbsp; **[Case study](https://adityasidham.site/fitform)** &nbsp;|&nbsp; **[Run it](#run-it)** &nbsp;|&nbsp; **[How it works](#how-it-works)** &nbsp;|&nbsp; **[Test results](#test-results)** &nbsp;|&nbsp; **[2023 prototype](#the-2023-prototype)** &nbsp;|&nbsp; **[Patent](#patent-application)**

</div>

<br>

**[Try it in your browser](https://adityasidham.github.io/FitformAPP/).** It's free, needs no account, and your video never leaves your device.

Prop up a laptop or phone, step back, and train. A 3D athlete does what you do. FitForm counts out loud, and when something's off, the joint turns red, a blue body shows you the right way, and the coach tells you what to change.

> **Coach:** Alright, squats. Step back until I can see your feet.<br>
> **Coach:** One... *A little deeper*... Two. *That's the one.*

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/demo.jpg">
    <img src=".github/readme/demo.webp" alt="The workout screen in an arena. A 3D athlete with a loaded barbell copies the lifter on camera. The first squat counts. The second stops too high, so her hips turn red, a blue body steps out beside her and squats to the right depth, and the words say too shallow. The third squat is deep enough and counts" width="100%">
  </picture>
</p>

<p align="center"><sub>The app at work, with its own tracking, counting and corrections. FitForm's 3D athlete stands in front of the camera here, so no real person had to be filmed.</sub></p>

- **Sure before it starts.** Nothing moves and nothing counts until it has been 70% sure of a person for a full second. A dark picture gets cleaned up first, and if that isn't enough, the coach asks for a lamp.
- **See what it sees.** One button opens a panel next to the athlete. It shows all 33 points on your picture, how sure it is of you and of the exercise, the light, the speed, and a moving line of every rep. [Open the demo with it](https://adityasidham.github.io/FitformAPP/?demo&see), no camera needed.
- **A camera check that helps.** A ring fills as it gets sure of you, and the coach says which way to move. If your legs go out of view later, a squat pauses and tells you, while a shoulder press keeps counting.
- **A right way that fits you.** The blue body is built from your own pose and proportions, not a stock animation. The view swings to the angle that shows the mistake best.
- **Three lights for every rep.** Depth, form and control, like the three referees at a lifting meet. White is good and red is a mistake. Dark means the camera couldn't tell, and FitForm says so instead of guessing.
- **Replay while you rest.** The rep to fix plays in slow motion next to the right one. When there's nothing to fix, your last rep plays next to your best one, in step from start to end. The bar draws its path in the air, so you see where it drifts. Drag through it, or look from the front, side or top.
- **A squat lab.** What if you held your knees back, stood wider or went deeper? Move a slider and see the load shift between knees, hips and lower back. It starts from your own last squat, needs no camera, and [was checked against six studies](#the-squat-lab-next-to-six-studies).
- **With or without weight.** One switch changes the room, the exercises, the rest times and the coach's words. Lift a barbell with the right plates on it, or a pair of dumbbells.
- **A video of your set to share.** The 3D athlete does your set again in front of a giant count, with a light for every rep and the coach counting along. It's made on your device, and your camera picture isn't in it.
- **Works without internet.** Once you've opened it, it opens again with no signal. One download of 67 MB adds the tracker and the coach's voice, and then you can train in any basement. It installs like an app too.
- **Free mode.** Do any exercise. It learns the movement from your first few reps, counts, names the ones it knows, and compares each rep with your best.
- **As much coaching as you want.** Full coaching, numbers only, or silent with the count and corrections on screen.
- **Hands-free between sets.** Hold one hand up for two seconds to start, resume or end your rest.
- **Your workouts, on your device.** A calendar, your personal bests and every set you've done. Save a copy, load it on another device, repeat the last one, or delete them all.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/opening.jpg">
    <img src=".github/readme/opening.webp" alt="How the home page opens. In a dark, empty arena, points of light appear where a body's joints are, and squat. On the way up a man with a loaded barbell fills in around them, from his feet to his head. The lights come on, the crowd appears, and the sign behind him says Your double" width="100%">
  </picture>
</p>

<p align="center"><sub>The home page opens with what the tracker sees. The points squat, and on the way up your double fills in around them.</sub></p>

<p align="center">
  <img src=".github/readme/home.jpg" alt="Four moments of the home page. The athlete stands with a barbell under the words Train with your double. He stops too high, with 25 centimetres to go. A blue body shows the right depth. Then the rep counts" width="100%">
</p>

<p align="center"><sub>The home page is one squat. You scroll, he moves.</sub></p>

<p align="center">
  <img src=".github/readme/lab.jpg" alt="The squat lab. An athlete squats, seen from the side, with an upright line through the middle of his feet. Lines show how far lower back, hip and knee are from it. On the right are sliders for depth, knees, stance and weight. Holding the knees back takes 23% off the knees, and puts 22% more on the hips and 32% more on the lower back" width="100%">
</p>

<p align="center"><sub>The squat lab. The further a joint is from the upright line, the harder it works.</sub></p>

<p align="center">
  <img src=".github/readme/see.jpg" alt="A set of squats with the panel open. On the left, the 3D athlete with a barbell and a big three. On the right, the camera picture with a mint point on every joint. Under it are two meters, one for how sure it is of a person and one for how sure it is of squats, and a line that dips three times, with a number at the bottom of every dip" width="100%">
</p>

<p align="center"><sub>What it sees. The brighter a point, the surer the tracker. The line is what the rep network makes of it, with a number for every rep that counted.</sub></p>

<p align="center">
  <img src=".github/readme/best.jpg" alt="The rest screen. The last squat of a set plays next to the best one, a blue body that goes deeper. Two lines in the air show the way the bar went, white for this rep and blue for the best one" width="100%">
</p>

<p align="center"><sub>A rest with nothing to fix. White is the bar's path in this rep, blue is the path in your best one.</sub></p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/clip.jpg">
    <img src=".github/readme/clip.webp" alt="A video of a set of squats with 100 kilos. The athlete squats in front of a number as tall as he is, which goes up with every good rep. Below, a white light goes on for a good rep and a red one for a mistake" width="44%">
  </picture>
</p>

<p align="center"><sub>The video FitForm made of this set, ready to share.</sub></p>

| <img src=".github/readme/check.jpg" alt="The camera check in a sunlit gym. A 3D athlete stands where you stand, a ring around her is more than half full, and a small camera picture shows the points the tracker found" width="100%"><br><sub>The camera check. The ring fills while it gets sure of you.</sub> | <img src=".github/readme/rest.jpg" alt="The rest screen in the arena. A big number counts down the seconds. The athlete squats with red knees that cave in, next to a blue body whose knees stay out" width="100%"><br><sub>Your rest. The rep to fix, next to the right one.</sub> |
|---|---|
| <img src=".github/readme/results.jpg" alt="The results. 17 reps, and the advice that the knees caved in on 2 of 13 squats. For each rep there are three lights, how deep it went against a target line, and the seconds down and up" width="100%"><br><sub>The results. Pick any rep and watch it again.</sub> | <img src=".github/readme/past.jpg" alt="Past workouts. A calendar of training days, personal bests, and a chart of a lift getting heavier over seven weeks" width="100%"><br><sub>Past workouts, with made-up numbers. Nothing here leaves your device.</sub> |

<p align="center">
  <img src=".github/readme/phones.jpg" alt="Four phone screens: the camera check, a squat that was too shallow with the blue body beside the athlete, the results, and past workouts" width="100%">
</p>

<p align="center"><sub>The same app in a phone's browser.</sub></p>

| With weight | Without weight |
|---|---|
| Squat, deadlift, shoulder press, curl, bent-over row, lunge, lateral raise | Squat, push-up, lunge, jumping jack, sit-up, glute bridge, plank |

A rep that stops short isn't counted, and the coach says why. It stays quiet when your form is fine or the camera can't see you well. The camera also can't tell what's on your bar, so FitForm uses the weight you set.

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

The coach's 814 recordings are already made, in the Heart voice from [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), an open speech model. To change them, edit [`voice/lines.json`](voice/lines.json) and record again. That's free too, and runs on your computer with Python 3.11 to 3.13.

```bash
pip install -r voice/requirements.txt
```

```bash
python3 voice/record.py
```

Only changed lines are recorded. The first run downloads two models (about 840 MB). To hear another voice first, add `--try am_michael`.

## How it works

<p align="center">
  <img src=".github/readme/steps.jpg" alt="What happens to one camera picture, in six steps. It's cleaned up. Is anyone there? Where are your joints? How far down are you? Your double moves. The coach speaks" width="100%">
</p>

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 24, "rankSpacing": 32, "padding": 10}}}%%
flowchart LR
    C["<b>Camera</b>"] --> P["<b>Body</b><br>dark pictures<br>cleaned, then<br>MediaPipe finds<br>33 points in 3D"]
    C --> H["<b>Hands</b><br>RTMPose finds<br>21 points each"]
    P --> S["<b>Sure of you?</b><br>70% for a full<br>second, then each<br>joint as far as it<br>can be trusted"]
    H --> S
    S --> A["<b>3D athlete</b><br>three.js"]
    S --> N["<b>Rep network</b><br>trained in JAX,<br>15 readings<br>a second"]
    N --> V["<b>Three lights</b><br>good, wrong<br>or can't tell"]
    V --> B["<b>Blue body</b><br>your pose,<br>corrected"]
    V --> K["<b>Coach</b><br>814 recorded<br>lines"]
```

Everything runs in your browser. There is no server. The trackers work in the background, each in its own worker, so the 3D stays smooth while they think.

**Nothing leaves your device.** Google's tracking library normally reports how fast it runs and how it's used, never pictures. FitForm blocks that as well. The page may only load its own files, and a test watches a whole workout to make sure nothing is sent anywhere.

**Sure before it trusts anything.** A tracker always gives an answer, even in an empty room. So FitForm waits until the answer has been good for a full second. After that each joint follows only as fast as the tracker is sure of it. One it can't see keeps its place on the body instead of flapping about, and legs that are out of the picture aren't drawn at all.

**A body that can't fall apart.** A tracker's points jitter, and its limbs change length from frame to frame. The athlete takes only directions from it and keeps its own bone lengths. Knees, hips and backs can't bend in ways a body can't, and feet stay planted until the picture shows them moving.

**Calm, and still close behind you.** Every filter that takes a twitch out also holds the athlete back, and there were two in a row. Now the counting keeps the first one and he only gets the second, so he's 0.075 seconds behind you instead of 0.096, and no less calm. Guessing ahead from how fast each joint moves was tried too. On real people it won less than a hundredth of a second and brought twitches back, so it isn't in there.

**Counting that adapts to you.** For seven common exercises, a small recurrent network says how far into a rep you are, 15 times a second. It was trained in JAX on real workout videos and on sets drawn by the app's own figure. It has about 32,000 weights and runs in plain TypeScript. A swing counts against the size of your own last few, so tired reps still count. Joint angles are only used to judge how good each rep was.

**Counting without knowing the exercise.** Free mode turns each frame into joint angles and finds the combination that's repeating. A rep counts only if the whole body follows the same path as the ones before, so most fidgeting doesn't.

**The benefit of the doubt.** On a slow machine, the bottom of a fast squat falls between two camera frames. FitForm works out how much further you could have gone in that gap, and doesn't call a rep shallow unless it's sure.

**You can watch it think.** See what it sees shows the numbers the app is working with right now: how sure the tracker is of every point, and what the rep network says. In a dark room you get the camera's picture next to the cleaned one. A test makes sure the open panel costs the tracker less than 5% of its speed.

**The squat lab is plain physics.** Nothing in it was trained. Somebody of average size has to stay in balance over the middle of their feet, bar included. The load on a joint is then the weight above it, times how far that weight is from the joint. It's an estimate for holding still, and not medical advice.

**No waiting for speech.** A cue is useless if it arrives a rep late. So every line is recorded ahead of time, and the ones you hear mid-set are loaded before you start.

**It can't make numbers up.** The talk between sets is put together from recorded sentences, and the numbers come straight from the set. A test checks that every line the coach can say has a recording.

**The video isn't a screen recording.** Each picture of your set is drawn by itself and stamped with the time it belongs to. So the video is smooth on a slow phone too, and the coach's counting lands on the right picture. Your browser writes the file, as MP4 where it can and WebM where it can't. If it can't write sound, the video is silent.

**Smooth from the first second.** The page starts with a picture of the same dark arena the opening begins in, so nothing jumps when the 3D takes over. What's needed later, such as the gym and the blue body, gets ready in small pieces, and only while nothing on the page moves. A phone starts with half the pixels and gets more only when there's time for them.

**Works offline, but never gets stuck on an old version.** A service worker keeps the 6 MB the page opens with. The big files only come when you ask, and after a break the download goes on where it stopped. Every file's address changes with what's in it, and the page itself comes from the internet first. The kept one only opens when there is none, or when it takes longer than three seconds. A test switches the server off for real, reloads the page and starts the tracker.

**A second model checks the voice.** Speech models can garble very short lines: one take of "Six." came out as a different word. So a speech recogniser listens to each take while recording, and picks one it hears as written.

## Test results

The videos are real workouts from the internet, from the [RepCount](https://arxiv.org/abs/2204.01018) dataset, with labelled counts. The settings were tuned on 130 of them. Nothing was trained or tuned on the other 151, so the last column is the one to go by.

| Sets counted right, within one rep | Goal | First version | Tuned on | Never seen |
|---|---|---|---|---|
| Squat | 75% | 47% | 67% | **83%** (15 of 18) |
| Jumping jack | 90% | 60% | 80% | **69%** (18 of 26) |
| Push-up | 70% | 50% | 67% | **44%** (7 of 16) |
| Sit-up | 60% | 28% | 28% | **40%** (8 of 20) |
| Free mode, any movement | 60% | | 51% | **60%** (90 of 151) |

**Only squats reached their goal.** Free mode came to 59.6%. [PoseRAC](https://github.com/MiracleDance/PoseRAC), a published method trained for this dataset, reports 56% on the same videos, though its misses are smaller on average. Push-ups and sit-ups fell short because the tracker often loses people who are lying down. So for now they only count, with corrections off, and the app says so before you start.

| What else | Result | Tested on |
|---|---|---|
| Wrong corrections | 6 in 1,475 squats and jumping jacks | The same videos. Every correction was checked by eye |
| Twitches of the 3D athlete | 4 a minute, down from 15 | Six exercises, on the videos it had never seen |
| Finding a person in a very dark room | 68% of pictures, up from 41% | 15 workout videos, with the darkness simulated |
| Starting in an empty room | Never | The same rooms with the person painted out |
| Coached squats | 8 of 8 reps and no false corrections, three times out of three | One real phone clip, filmed at 45 degrees and played as the camera |
| Free mode, nobody exercising | 5 reps, all at one moment | 24 minutes of simulated walking, stretching and picking things up |
| Coached exercises on a slow machine | 85 of 88 clean sets counted right, one rep corrected by mistake | A scripted figure at 6 frames a second, with a quarter of the frames lost |
| How closely the athlete copies you | Within 4 degrees in a typical frame, within 12 in 19 of 20 | Knees, hips and back in the real clip, against the tracker |
| How far the athlete is behind you | 0.075 s, down from 0.096 | 113 workout videos at 30 pictures a second. The tracker's own time comes on top |
| How far the home page is behind your scroll | 0.12 s at most, down from 0.35 | Until the words, the athlete and the camera are 90% there |
| Longest pause in the home page's first seconds | 0.05 s, down from 0.1 | 12 visits before and 12 after, leaving out the time to draw, because the test machine has no graphics card |
| From the coach's decision to its voice | 42 ms (median) | Headless Chromium on Linux |
| From the camera frame to the voice | About 200 ms (median) | The same machine, which has no graphics card |

The [full results](web/eval/README.md) show every exercise, every correction and how each number was measured.

### The squat lab next to six studies

| What changes in the squat | Measured in a laboratory | The lab |
|---|---|---|
| Knees held back: load on the knees | 22 to 25% less | 23 to 24% less |
| Knees held back: load on the hips | 7 to 15% more | 4 to 6% more. **Too little** with weight on the bar |
| Bar as heavy as the lifter: load on one knee | 150 ± 51 N·m, and 117 ± 34 with the knees held back | 127 and 97 N·m |
| Three stances: how hard the feet push outwards | 2.5, 8.2 and 13.6% of how hard they push down | 3.0, 6.2 and 10.7% |
| Feet much wider: load on the knees | More | 8% more |
| Feet much wider: load on the hips | More in one study, less in another | 6% less |
| Hips well below the knees instead of level: load on the knees | 9 to 26% more | 2 to 5% less. **Wrong way** |
| Nine ways to stand: same pattern as measured, where 1.0 is perfect | | Knees 0.94, hips 0.87, lower back **0.25** |

So the lab is good at knees and rough for the lower back, and the page says so. [The studies and all numbers](web/eval/README.md#the-squat-lab).

### What's less certain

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

[`prototype/`](prototype) is where this started, in November 2023: a Streamlit app that counts curls on each arm, shoulder presses and squats. I built it as one of four on a student team. The work became a published Indian patent application with me as a co-applicant.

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
│   ├── src/sw.ts          opens the site when there's no internet
│   ├── public/voice/      the recorded clips
│   ├── tools/body/        turns two Rocketbox characters into the athletes
│   ├── tools/hands/       shrinks the hand tracker's model to a quarter
│   ├── tools/rooms/       builds the arena's crowd and the gym with its light
│   ├── tools/*.mjs        takes this page's pictures and films its demo and its opening
│   ├── eval/              how well it counts, how the rep network is trained, and the squat lab's studies
│   ├── tests/             unit tests, with landmarks from a real clip
│   └── e2e/               whole workouts in a real browser
└── prototype/             the 2023 Streamlit app and its tests
```

<p align="right"><a href="#readme-top">Back to top</a></p>

## Credits

Pose tracking is [MediaPipe](https://github.com/google-ai-edge/mediapipe), hands are tracked by RTMPose from [MMPose](https://github.com/open-mmlab/mmpose), shrunk with `web/tools/hands/small.py` and run by [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT), and the voice is [Kokoro](https://github.com/hexgrad/kokoro) (all three models Apache 2.0). The recordings are checked with NVIDIA's [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (CC BY 4.0), run by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache 2.0). The test landmarks come from a squat clip in [phone2humanoid](https://github.com/samuelogundipe/phone2humanoid) (MIT). The 3D is drawn with [three.js](https://github.com/mrdoob/three.js) (MIT), videos are written with [Mediabunny](https://github.com/Vanilagy/mediabunny) (MPL 2.0), and the athletes and the crowd are characters from Microsoft's [Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) library (MIT, [licence](web/public/body/LICENSE.txt)), the athletes in FitForm's kit. The rep network was trained with [JAX](https://github.com/jax-ml/jax) (Apache 2.0) on videos from [RepCount](https://arxiv.org/abs/2204.01018), and counting was tested on others from the same set. The videos themselves aren't in this repository. Type is [Anybody](https://github.com/Etcetera-Type-Co/Anybody) and [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) (OFL).

## Author

**Aditya Sidham**, applied AI, iOS and backend engineer in Los Angeles.

[![Website](https://img.shields.io/badge/adityasidham.site-7C93FF?style=for-the-badge&labelColor=0D1424)](https://adityasidham.site)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adityasidham/)
[![GitHub](https://img.shields.io/badge/More%20projects-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AdityaSidham)
