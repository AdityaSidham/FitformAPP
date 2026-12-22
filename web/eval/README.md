# How well does it count?

This folder measures how often FitForm counts right on real people, with a coach and in free mode.

## Results

The clips are the validation set of [RepCount](https://arxiv.org/abs/2204.01018): real workout videos from the internet, with labelled counts. Settings were chosen on these same clips, so expect somewhat lower numbers on new videos.

> **The test set hasn't been run on this version yet.** It's used once, when everything else is finished. An earlier version, without the rep network, got 53% within one rep there in free mode.

### With a coach

| Exercise | Clips | Exactly right | Within one rep | Goal | Before | Reps corrected |
|---|---|---|---|---|---|---|
| Jumping jack | 15 | 53% | **80%** | 90% | 60% | 7 of 386 |
| Squat | 15 | 53% | **67%** | 75% | 47% | 2 of 213 |
| Push-up | 18 | 50% | **61%** | 70% | 50% | Off |
| Sit-up | 18 | 11% | **28%** | 60% | 28% | Off |

"Before" is the version that judged everyone by the same fixed angles. With 15 to 18 clips an exercise, one clip moves a number by about 6 points.

**None of the four reached its goal.** Push-ups and sit-ups only count for now, with corrections off, and the app says so before you start. Sit-ups didn't improve at all. In several of those clips the body tracker loses somebody lying down, and there's nothing left to count.

**Squats and jumping jacks still get corrections,** because the corrections themselves are rarely wrong. All 9 it gave in these 599 reps were checked by eye. Six were fair: the arms only came up to the shoulders. Three weren't: somebody walking about between reps, a cut in the video, and somebody starting another exercise. This can't show how many real mistakes it misses, because nobody has labelled those.

**The other eight exercises have no labelled videos here.** Deadlift, press, curl, row, lunge, lateral raise, bridge and plank have only been tested with a scripted figure. The app marks them as less tested.

### Free mode

Free mode counts any movement, without being told which one.

| Exercise | Clips | Exactly right | Within one rep |
|---|---|---|---|
| Squat | 15 | 47% | 80% |
| Front raise | 19 | 42% | 79% |
| Jumping jack | 15 | 47% | 73% |
| Push-up | 18 | 56% | 67% |
| Pull-up | 14 | 29% | 50% |
| Sit-up | 18 | 17% | 44% |
| Battle rope | 3 | 33% | 33% |
| Bench press | 13 | 15% | 31% |
| Pommel horse | 15 | 0% | 0% |
| **All** | **130** | **32%** | **54%** |

That's up from 50% before the rep network, and still short of 60%, the figure reported for [PoseRAC](https://arxiv.org/abs/2308.08632), a pose-based method trained on this dataset.

Some of these clips are harder than a normal session. They cut between angles, show other people, and hide the lifter behind benches. The tracker often can't follow a gymnast on a pommel horse or somebody lying on a bench, and FitForm can only count what the tracker sees.

### People who aren't exercising

24 minutes of simulated walking, reaching, stretching and picking things up. Nothing here should count.

| Mode | Reps counted by mistake |
|---|---|
| Free mode | 5, all at one moment |
| Squat, deadlift, row, lateral raise, push-up, sit-up, bridge | 0 |
| Jumping jack | 2 |
| Lunge | 5 |
| Shoulder press | 6 |
| Curl | 8 |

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

That also writes [`results.json`](results.json). The RepCount videos aren't in this repository. Get them from [their authors](https://github.com/SvipRepetitionCounting/TransRAC).
