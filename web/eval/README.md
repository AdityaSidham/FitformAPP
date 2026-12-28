# How well does it work?

This folder measures how often FitForm counts right on real people, how calmly the athlete copies them, and how well it sees in the dark.

## Results

The clips are the validation set of [RepCount](https://arxiv.org/abs/2204.01018): real workout videos from the internet, with labelled counts. Settings were chosen on these same clips, so expect somewhat lower numbers on new videos.

> **The test set hasn't been run on this version yet.** It's used once, when everything else is finished. An earlier version, without the rep network, got 53% within one rep there in free mode.

### With a coach

| Exercise | Clips | Exactly right | Within one rep | Goal | Before | Reps corrected |
|---|---|---|---|---|---|---|
| Jumping jack | 15 | 53% | **80%** | 90% | 60% | 7 of 384 |
| Squat | 15 | 53% | **67%** | 75% | 47% | 2 of 213 |
| Push-up | 18 | 50% | **67%** | 70% | 50% | Off |
| Sit-up | 18 | 11% | **28%** | 60% | 28% | Off |

"Before" is the version that judged everyone by the same fixed angles. With 15 to 18 clips an exercise, one clip moves a number by about 6 points.

**None of the four reached its goal.** Push-ups and sit-ups only count for now, with corrections off, and the app says so before you start. Sit-ups didn't improve at all. In several of those clips the body tracker loses somebody lying down, and there's nothing left to count.

**Squats and jumping jacks still get corrections,** because the corrections themselves are rarely wrong. All 9 it gave in these 597 reps were checked by eye. Six were fair: the arms only came up to the shoulders. Three weren't: somebody walking about between reps, a cut in the video, and somebody starting another exercise. This can't show how many real mistakes it misses, because nobody has labelled those.

**The other eight exercises have no labelled videos here.** Deadlift, press, curl, row, lunge, lateral raise, bridge and plank have only been tested with a scripted figure. The app marks them as less tested.

### Free mode

Free mode counts any movement, without being told which one.

| Exercise | Clips | Exactly right | Within one rep |
|---|---|---|---|
| Front raise | 19 | 47% | 74% |
| Jumping jack | 15 | 47% | 73% |
| Squat | 15 | 47% | 73% |
| Push-up | 18 | 56% | 67% |
| Pull-up | 14 | 29% | 50% |
| Battle rope | 3 | 0% | 33% |
| Sit-up | 18 | 6% | 33% |
| Bench press | 13 | 15% | 31% |
| Pommel horse | 15 | 0% | 0% |
| **All** | **130** | **31%** | **51%** |

The version before the person check got 54% here, which is four clips more. On the 743 training clips the two are the same, 71%, so the change is most likely luck. It still falls short of 60%, the figure reported for [PoseRAC](https://arxiv.org/abs/2308.08632), a pose-based method trained on this dataset.

Some of these clips are harder than a normal session. They cut between angles, show other people, and hide the lifter behind benches. The tracker often can't follow a gymnast on a pommel horse or somebody lying on a bench, and FitForm can only count what the tracker sees.

It also says what you're doing once it's sure. Of the 93 sets it counted in these seven movements, it named 77% right and 6% wrong. The rest it called "Your movement".

| Movement | Sets counted | Named right | Not sure | Wrong |
|---|---|---|---|---|
| Push-up | 18 | 94% | 6% | 0% |
| Sit-up | 12 | 92% | 0% | 8% |
| Jumping jack | 15 | 80% | 20% | 0% |
| Squat | 12 | 75% | 17% | 8% |
| Front raise | 17 | 65% | 24% | 12% |
| Pull-up | 11 | 64% | 18% | 18% |
| Bench press | 8 | 63% | 38% | 0% |

### How calmly the athlete moves

A body tracker is often wrong about an arm it can't see, and the wrong answer changes from picture to picture. This counts how often that shows. A jump is a limb more than 15° off its own smooth path. A spin is the whole body turning more than 20° off for a moment.

| Movement | Jumps a minute, before | Now | Spins a minute, before | Now | Impossible postures, before | Now |
|---|---|---|---|---|---|---|
| Push-up | 21 | **2** | 0 | 0 | 0.7% | 0.0% |
| Front raise | 16 | **5** | 2.0 | 0 | 1.0% | 0.1% |
| Jumping jack | 32 | **5** | 4.6 | 0 | 0.9% | 0.0% |
| Squat | 65 | **6** | 6.5 | 0 | 2.5% | 0.7% |
| Pull-up | 80 | **9** | 14.5 | 0 | 2.9% | 0.9% |
| Sit-up | 145 | **18** | 11.0 | 0 | 5.0% | 1.8% |
| **These six** | **62** | **7** | **6.5** | **0** | **2.3%** | **0.6%** |

"Before" is the version that trusted every joint the same. The price is delay: on joints the tracker is sure of, the athlete is 9.8° behind it on average, and was 9.1° before.

Three things did this. Nothing moves until it has been at least 70% sure of a person for a full second. After that each joint follows only as fast as the tracker is sure of it. And knees, hips and the back can't bend in ways a body can't.

### In the dark

15 workout videos, five exercises, four seconds each. The darkness is simulated: fewer photons, more grain, then the extra gain a webcam adds. For the empty rooms, the person was painted out of the same pictures. Everything runs in a real browser, on the app's own tracker.

| The room | Finds the person, before | Now | Sure within 4 seconds, before | Now |
|---|---|---|---|---|
| Enough light | 100% of pictures | 99% | 100% of videos | 100% |
| Dim, a twentieth of the light | 91% | **98%** | 93% | **100%** |
| Very dark, a seventieth | 41% | **68%** | 40% | **73%** |
| Empty | 6% | 2% | 0% | 0% |
| Empty and very dark | 0% | 0% | 0% | 0% |

The tracker still sees a person in 2% of the pictures of empty rooms, but never for long enough to be sure of one, so nothing starts.

What helped was averaging the still parts of the picture over time, which takes the grain out, and only while there's grain. Brightening the picture, blurring it and making it smaller all made things worse. Joints are harder than people: in the very dark rooms, 51% of all joints were where the tracker puts them in good light, up from 32%.

### People who aren't exercising

24 minutes of simulated walking, reaching, stretching and picking things up. Nothing here should count.

| Mode | Reps counted by mistake |
|---|---|
| Free mode | 5, all at one moment |
| Squat, deadlift, row, lateral raise, push-up, sit-up, bridge | 0 |
| Jumping jack | 2 |
| Curl | 3 |
| Lunge | 4 |
| Shoulder press | 6 |

The rep network was trained on people drawn by the same simulator, with different random numbers, so this flatters it.

## How it counts

A small network reads the body 15 times a second and says how far into a rep you are. It's two networks averaged, each with a layer of 40, a memory of 48 and one pair of outputs for each of seven exercises. They were trained on RepCount's training videos and on sets drawn by the app's own figure. [`model/`](model) has the training code. The weights are in [`reps.json`](../src/engine/reps.json).

A bigger body tracker didn't help. On 43 validation clips in free mode, MediaPipe's 31 MB model got 40% within one rep. The 9 MB model the site uses got 49%. That was measured before the rep network.

## Run it

From the `web` folder. This part needs no videos:

```bash
npm run eval
```

To test it on your own, write a `labels.csv` with a line for each video (`file,action,count`), then turn the videos into body positions. No pictures are kept.

```bash
python3 eval/track.py labels.csv folder-of-videos folder-for-results
```

```bash
npm run eval -- folder-for-results
```

That also writes [`results.json`](results.json). To see how it does in the dark, make darker copies of some videos, then let the app's own tracker look at them in a browser:

```bash
python3 eval/dark.py folder-of-videos folder-for-pictures
```

```bash
npm run eval:light -- folder-for-pictures
```

The RepCount videos aren't in this repository. Get them from [their authors](https://github.com/SvipRepetitionCounting/TransRAC).
