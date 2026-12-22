# How well does free mode count?

Free mode counts any movement, without being told which one. This folder measures how often it's right.

## Results

The clips are the validation and test sets of [RepCount](https://arxiv.org/abs/2204.01018): real workout videos from the internet, with labelled counts. Free mode was tuned on the validation clips only.

| Clips | How many | Exactly right | Within one rep | Average error |
|---|---|---|---|---|
| Validation | 130 | 25% | 50% | 0.42 |
| **Test** | **151** | **30%** | **53%** | **0.39** |

The error is the difference between the two counts, divided by the real one.

The goal was to beat 60% within one rep, the figure reported for [PoseRAC](https://arxiv.org/abs/2308.08632), a pose-based method trained on this dataset. **It didn't.** The exercise makes a big difference:

| Exercise | Test clips | Exactly right | Within one rep |
|---|---|---|---|
| Jumping jack | 26 | 50% | 81% |
| Squat | 18 | 39% | 72% |
| Pull-up | 19 | 32% | 68% |
| Front raise | 18 | 39% | 61% |
| Push-up | 16 | 38% | 56% |
| Sit-up | 20 | 25% | 50% |
| Bench press | 18 | 11% | 17% |
| Pommel horse | 15 | 0% | 0% |
| Others | 1 | 0% | 0% |

Some of these are harder than a normal session. The videos cut between angles, show other people, and hide the lifter behind benches. The body tracker often can't follow a gymnast on a pommel horse or somebody lying on a bench, and free mode can only count what the tracker sees.

**People who aren't exercising.** In 24 minutes of simulated walking, stretching and picking things up, it wrongly started counting twice, 8 reps in all.

**A bigger tracker didn't help.** On 43 validation clips, MediaPipe's 31 MB model got 40% within one rep. The 9 MB model the site uses got 49%.

The coached exercises use their own rules instead, because the app knows what you're doing. These numbers don't describe them.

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
