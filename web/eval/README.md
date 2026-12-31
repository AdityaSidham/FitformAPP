# How well does it work?

This folder measures how often FitForm counts right on real people, how calmly the athlete copies them, how well it sees in the dark, and how close [the squat lab](#the-squat-lab) comes to real laboratories.

## Results

The clips are from [RepCount](https://arxiv.org/abs/2204.01018): real workout videos from the internet, with labelled counts. There are two sets of them here:

- **Tuned on:** the 130 videos of its validation set. Settings were chosen on these.
- **Never seen:** the 151 videos of its test set. This version ran on them once, on 28 December 2026, when its counting was finished. On 31 December the athlete learned to follow you more closely, so it ran on them once more. Every count came out the same, and only the parts about [how the athlete moves](#how-calmly-the-athlete-moves) changed. An earlier version, without the rep network, had been run on them once before and got 53% within one rep in free mode. One more video in that set has no reps at all, so it isn't scored.

So the last number in each table is the one to go by.

### With a coach

Sets counted right, within one rep:

| Exercise | Goal | First version | Tuned on | Never seen |
|---|---|---|---|---|
| Jumping jack | 90% | 60% | 80% (12 of 15) | **69%** (18 of 26) |
| Squat | 75% | 47% | 67% (10 of 15) | **83%** (15 of 18) |
| Push-up | 70% | 50% | 67% (12 of 18) | **44%** (7 of 16) |
| Sit-up | 60% | 28% | 28% (5 of 18) | **40%** (8 of 20) |

Exactly right on the never seen videos: jumping jacks 35%, squats 67%, push-ups 25%, sit-ups 15%. The first version judged everyone by the same fixed angles, and was measured on the tuned on videos. With 15 to 26 clips an exercise, one clip moves a number by 4 to 7 points.

**Only squats reached their goal.** Push-ups and sit-ups only count for now, with corrections off, and the app says so before you start. In several of those clips the body tracker loses somebody lying down, and there's nothing left to count.

### Corrections

Squats and jumping jacks get corrections. These are all the reps it corrected:

| | Tuned on | Never seen |
|---|---|---|
| Jumping jack | 7 of 384 reps | 9 of 732 |
| Squat | 2 of 213 | 3 of 146 |
| Fair, checked by eye | 6 of 9 | 9 of 12 |

The fair ones were jumping jacks with the arms only up to the shoulders, and one squat folded right down to the floor. The six wrong ones, out of 1,475 reps, weren't reps at all: three times somebody was walking about, picking something up or stepping under the bar, once somebody started another exercise, and twice the video itself was cut in the middle of a movement.

This can't show how many real mistakes it misses, because nobody has labelled those.

The three lights only judge what the camera can show. On the never seen videos, depth could be judged in 96% of squats and 85% of jumping jacks, form in 97% and 78%, and control in 92% of squats. For the rest the light stays dark.

**The other eight exercises have no labelled videos here.** Deadlift, press, curl, row, lunge, lateral raise, bridge and plank have only been tested with a scripted figure. The app marks them as less tested.

### Free mode

Free mode counts any movement, without being told which one.

| Exercise | Tuned on: clips | Within one rep | Never seen: clips | Exactly right | Within one rep |
|---|---|---|---|---|---|
| Jumping jack | 15 | 73% | 26 | 42% | **85%** |
| Pull-up | 14 | 50% | 19 | 37% | **84%** |
| Squat | 15 | 73% | 18 | 44% | **78%** |
| Front raise | 19 | 74% | 18 | 33% | **72%** |
| Push-up | 18 | 67% | 16 | 31% | **63%** |
| Sit-up | 18 | 33% | 20 | 20% | **50%** |
| Bench press | 13 | 31% | 18 | 6% | **28%** |
| Pommel horse | 15 | 0% | 15 | 0% | **0%** |
| Something else | 3 | 33% | 1 | 0% | **0%** |
| **All** | **130** | **51%** | **151** | **28%** | **60%** |

The goal was 60%, and 90 of 151 is 59.6%. [PoseRAC](https://github.com/MiracleDance/PoseRAC), a pose-based method trained for this dataset, reports 56% on the same test set. It still misses by less on average: its mean error is 0.24 of the true count, and FitForm's is 0.34.

Some of these clips are harder than a normal session. They cut between angles, show other people, and hide the lifter behind benches. The tracker often can't follow a gymnast on a pommel horse or somebody lying on a bench, and FitForm can only count what the tracker sees.

It also says what you're doing once it's sure. Of the 110 never seen sets it counted in these seven movements, it named 73% right and 10% wrong. The rest it called "Your movement". On the tuned on videos that was 77% right and 6% wrong, of 93.

| Movement, never seen | Sets counted | Named right | Not sure | Wrong |
|---|---|---|---|---|
| Push-up | 14 | 93% | 0% | 7% |
| Jumping jack | 26 | 85% | 12% | 4% |
| Squat | 9 | 78% | 22% | 0% |
| Bench press | 12 | 75% | 0% | 25% |
| Sit-up | 18 | 72% | 22% | 6% |
| Pull-up | 16 | 69% | 19% | 13% |
| Front raise | 15 | 33% | 47% | 20% |

### How calmly the athlete moves

A body tracker is often wrong about an arm it can't see, and the wrong answer changes from picture to picture. This counts how often that shows on the athlete as he's drawn, 60 times a second. A jump is a limb more than 15° off its own smooth path. A spin is the whole body turning more than 20° off for a moment. "Before" is the version that trusted every joint the same.

| Movement, never seen | Jumps a minute, before | Now | Spins a minute, before | Now | Impossible postures, before | Now |
|---|---|---|---|---|---|---|
| Push-up | 7 | **0** | 1.0 | 0 | 1.2% | 0.1% |
| Front raise | 10 | **3** | 1.4 | 0 | 1.1% | 0.0% |
| Jumping jack | 21 | **12** | 5.0 | 0 | 0.8% | 0.2% |
| Squat | 15 | **2** | 0.9 | 0 | 0.8% | 0.1% |
| Pull-up | 8 | **1** | 2.0 | 0 | 1.5% | 0.5% |
| Sit-up | 28 | **3** | 1.2 | 0 | 1.7% | 0.5% |
| **These six** | **15** | **4** | **2.1** | **0** | **1.2%** | **0.2%** |
| These six, tuned on | 26 | 3 | 2.4 | 0 | 2.1% | 0.6% |

Of the 154 jumps left in the never seen videos, 94 are in one clip of jumping jacks at over two reps a second, where real movement looks like a jump to this measure. Without that clip it's under 2 a minute.

Until 30 December this table showed the tuned on videos and left out the last smoothing before he's drawn. It said 62 jumps a minute before and 7 after. Those can't be compared with the numbers above.

Three things did this. Nothing moves until it has been at least 70% sure of a person for a full second. After that each joint follows only as fast as the tracker is sure of it. And knees, hips and the back can't bend in ways a body can't.

### How far the athlete is behind you

Every filter that takes a twitch out also holds him back, and there were two in a row. Since 31 December the counting keeps the first one, and he only gets the second. This is how far he was behind the person in the 113 tuned on videos of gym exercises, on the joints the tracker is sure of. The tracker's own time comes on top.

| | Before | Now |
|---|---|---|
| Camera at 30 pictures a second | 96 ms | **75 ms** |
| At 15 | 118 ms | **94 ms** |

It didn't cost any calm: on the never seen videos, the six movements above went from 4.6 jumps a minute to 4.0. In the demo the person is drawn and never shakes, so there he can stay 19 ms behind.

The goal was 50 ms. The fastest setting that was tried came to 57 ms, with almost three times the jumps. Guessing ahead from how fast each joint moves didn't help either. On real people it won less than 10 ms, was less exact and added jumps. So neither is in there.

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

## The squat lab

The home page has a lab where you change one thing about a squat and see the load move between knees, hips and lower back. The numbers are worked out in the browser, in [`loads.ts`](../src/engine/loads.ts), without a network or a trained model:

- Somebody of average size stands the way you set it. How heavy each part of the body is, and where its middle is, comes from a published table ([de Leva 1996](https://doi.org/10.1016/0021-9290%2895%2900178-6)).
- They lean until everything together, bar included, is over the middle of the feet. If that can't be done, the lab says they'd fall.
- The load on a joint is the weight above it, times how far that weight is from the joint. With the feet apart, the floor also pushes them outwards, and that's in it too.

Nobody moves in this model. It's one still moment at the bottom, without the push that slows you down there, so most of its numbers are lower than what laboratories measured. That's why the lab talks about changes, in percent. It isn't medical advice.

`npm run eval:loads` puts it next to six studies. The misses are in here too:

| What changes | Measured | This model |
|---|---|---|
| **Knees held back behind the toes**, bar empty: knee load | −22.4% | −23.7% |
| Hip load | +6.9% | +6.1% |
| With 25% of the body's weight on the bar: knee load | −24.6% | −23.5% |
| Hip load | +11.3% | +4.8% |
| With 50%: knee load | −25.4% | −23.3% |
| Hip load | +14.6% | **+4.1%**, too little |
| **The body's weight on the bar**, knees free: load on one knee | 150 ± 51 N·m | 127 N·m |
| Knees held back | 117 ± 34 N·m | 97 N·m |
| **Feet apart** by 1, 1.25 and 1.5 times the hips: how hard they push outwards | 2.5%, 8.2%, 13.6% | 3.0%, 6.2%, 10.7% |
| **Feet 1.7 instead of 1.1 shoulder widths apart**: knee load | more | +7.8% |
| Hip load | more | **−5.7%**, the other way |
| **Hips well below the knees instead of level**, no weight: knee load | +9% | **−2%** |
| With 50% of the most they could lift | +20% | **−4%** |
| With 85% | +26% | **−5%** |

And nine ways to stand, three widths and three toe angles, with and without weight. 1.0 would mean the same pattern:

| Load on | Same pattern | Size, next to what was measured |
|---|---|---|
| Knees | 0.94 | 82% |
| Hips | 0.87 | 60% |
| Lower back | **0.25** | 70% |

So:

- **Trust the knees most.** Holding them back takes off about as much as in the laboratory, with all three weights.
- **Hips go the right way when the knees are held back,** but too little with more on the bar.
- **Wide stances are open.** Escamilla measured more load on the hips and Lorenzetti measured less, like this model. The lab says that the studies disagree.
- **Depth is where it's weakest.** Cotter measured clearly more load on the knees below level, and the model doesn't show it. The study doesn't say how far the shins leaned, so here they lean the same at both depths. Cotter's paper also names an older study of five women that found no difference. The lab mentions the higher load when you go deeper.
- **The lower back is a rough guess.** Which stance loads it more than another doesn't match the study at all.

The studies:

| Study | Who | What was used |
|---|---|---|
| [Lorenzetti 2012](https://journals.lww.com/nsca-jscr/fulltext/2012/10000/comparison_of_the_angles_and_corresponding_moments.29.aspx) | 20 people | Knees held back or free |
| [Fry 2003](https://pubmed.ncbi.nlm.nih.gov/14636100/) | 7 men | The same with a heavy bar. Its hip numbers are left out: they rise tenfold, which no other study here found |
| [Sinclair 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9503729) | 20 lifters | How hard the feet push outwards, how far shins lean |
| [Escamilla 2001](https://pubmed.ncbi.nlm.nih.gov/11404665/) | Lifters at a competition | Narrow and wide stances |
| [Lorenzetti 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6050697) | 21 lifters | Nine ways to stand |
| [Cotter 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4064719) | 16 men | Three depths, three weights |

## How it counts

A small network reads the body 15 times a second and says how far into a rep you are. It's two networks averaged, each with a layer of 40, a memory of 48 and one pair of outputs for each of seven exercises. They were trained on RepCount's training videos and on sets drawn by the app's own figure. [`model/`](model) has the training code. The weights are in [`reps.json`](../src/engine/reps.json).

A bigger body tracker didn't help. On 43 of the tuned on clips in free mode, MediaPipe's 31 MB model got 40% within one rep. The 9 MB model the site uses got 49%. That was measured before the rep network.

## Run it

From the `web` folder. This part needs no videos:

```bash
npm run eval
```

The squat lab next to the studies:

```bash
npm run eval:loads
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
