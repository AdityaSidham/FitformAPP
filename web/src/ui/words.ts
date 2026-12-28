// Every word the screens say about an exercise or a mistake.
import { EXERCISES, type Exercise, type ExerciseId, type FaultId } from '../engine/exercises';
import type { Need, Part } from '../engine/advice';
import type { Next } from '../engine/review';
import type { Why } from '../engine/session';
import type { LightName, Reason } from '../engine/verdict';
import type { Mode } from '../voice/player';
import type { Best } from './progress';

/** Dates and numbers follow the browser, as long as that's some kind of English like the rest. */
const own = globalThis.navigator?.language ?? ''; export const LANG = own.startsWith('en') ? own : 'en-GB';

/** What's wrong, and what to do about it. */
export const FAULTS: Record<FaultId, [wrong: string, fix: string]> = {
  shallow: ['Too shallow', 'Sink until you reach your target depth.'], knees: ['Knees caving in', 'Push them out over your toes.'], lean: ['Tipping forward', 'Keep your chest up.'],
  lockout: ['Arms not straight', 'Press until your elbows lock.'], arch: ['Leaning back', 'Squeeze your glutes and stay tall.'], short: ['Stopping short', 'Bring your hands up to your shoulders.'], swing: ['Swinging the weight', 'Keep your body still.'], elbows: ['Elbows drifting forward', 'Pin them to your sides.'],
  hinge: ['Not low enough', 'Push your hips further back.'], stand: ['Not standing all the way up', 'Finish tall, with your hips through.'], away: ['Weight drifting away', 'Keep it close to your legs.'], pull: ['Not pulling far enough', 'Pull your hands to your ribs.'], rise: ['Chest coming up', 'Hold the same lean all the way.'],
  raise: ['Not high enough', 'Lift to shoulder height.'], chest: ['Not low enough', 'Bring your chest closer to the floor.'], sag: ['Hips sagging', 'Brace your stomach and lift your hips.'], pike: ['Hips too high', 'Bring them level with your shoulders.'],
  reach: ['Hands not high enough', 'Bring them together overhead.'], wide: ['Feet too close', 'Jump them wider than your shoulders.'], sit: ['Not sitting all the way up', 'Bring your chest to your knees.'], drive: ['Hips not high enough', 'Lift until your body makes a straight line.'],
};
/** Everything that can turn a light red. */
export const REASONS: Record<Reason, [wrong: string, fix: string]> = { ...FAULTS, drop: ['Too fast on the way down', 'Count to two while you go down.'] };
/** What the three lights are called. Only some exercises are about how deep you go. */
export const lightName = (l: LightName, ex: Exercise) => (l === 'form' ? 'Form' : l === 'control' ? 'Control' : ex.depth ? 'Depth' : 'Range');
/** The same as something that happened. "on 3 of 12 squats" follows. */
const HAPPENED: Record<Reason, string> = {
  shallow: 'You stopped too high', knees: 'Your knees caved in', lean: 'You tipped forward', lockout: 'You didn’t straighten your arms', arch: 'You leaned back', short: 'You stopped short', swing: 'You swung the weight', elbows: 'Your elbows drifted forward',
  hinge: 'You didn’t go low enough', stand: 'You didn’t stand all the way up', away: 'The weight drifted away from you', pull: 'You didn’t pull far enough', rise: 'Your chest came up', raise: 'You didn’t lift high enough', chest: 'You didn’t go low enough',
  sag: 'Your hips sagged', pike: 'Your hips were too high', reach: 'Your hands didn’t go high enough', wide: 'You didn’t jump your feet wide enough', sit: 'You didn’t sit all the way up', drive: 'You didn’t lift your hips high enough', drop: 'You went down too fast',
};
/** More than one of an exercise. */
export const many = (ex: ExerciseId) => { const n = EXERCISES[ex].name.toLowerCase(); return n.endsWith('s') ? `${n}es` : `${n}s`; };
/** What to work on, and how. */
export function toDo(n: Next): [title: string, text: string] {
  if (n.kind === 'fix') return [`${HAPPENED[n.why]} ${n.of ? `on ${n.n} of ${n.of} ${many(n.exercise)}` : `${n.n === 1 ? 'once' : n.n === 2 ? 'twice' : `${n.n} times`} in the ${EXERCISES[n.exercise].name.toLowerCase()}`}.`, REASONS[n.why][1]];
  if (n.kind === 'unseen') { const place = PLACE[EXERCISES[n.exercise].stand]; return [`I couldn’t judge your ${lightName(n.light, EXERCISES[n.exercise]).toLowerCase()} on ${n.n} of ${n.of} ${many(n.exercise)}.`, `Next time, ${place[0].toLowerCase()}${place.slice(1)}.`]; }
  if (n.kind === 'counted') return ['Only counted for now.', `I can’t judge ${many(n.exercise)} well enough yet to correct them.`];
  if (n.kind === 'steady') return ['No red lights.', 'You stopped early. Finish every set before you make it harder.'];
  if (EXERCISES[n.exercise].timed) return ['You held it to the end.', 'If that felt easy, hold it ten seconds longer next time.'];
  return ['No red lights.', n.kg ? `If that felt easy, add ${n.kg} kg next time.` : `If that felt easy, do two more ${many(n.exercise)} a set next time.`];
}
/** What to do when the camera can't see enough of you to start, in as few words as it takes to read from three steps away, and why. */
export const NEEDS: Record<Need, [todo: string, why: string]> = {
  nobody: ['Step into the picture.', 'I can’t see you yet.'], feet: ['Step back a little.', 'I can’t see your feet.'], knees: ['Step back a little.', 'I can’t see your knees.'], hips: ['Step back a little.', 'I can’t see your hips.'],
  arms: ['Show me your arms.', 'Step back, or turn until they’re in view.'], back: ['Take a big step back.', 'You’re too close.'], left: ['Step to your left.', 'I only see part of you.'], right: ['Step to your right.', 'I only see part of you.'],
  still: ['Hold still.', 'I can see you. Stay in your start position for a moment.'], unsure: ['Step back.', 'I can’t see you clearly. Get your whole body in the picture.'],
  dark: ['Turn on a light.', 'It’s too dark for me to see you. A lamp in front of you works best.'], behind: ['Cover the light behind you.', 'It’s too bright. Close the curtain, or turn the camera.'],
  covered: ['Uncover the camera.', 'I can’t see anything.'], stand: ['Stand up for a moment.', 'I can’t find you down there. Get back down once I have you.'],
};
/** What the list says about the light. */
export const LIGHT = { good: 'Light', dark: 'More light would help', behind: 'Bright light behind you', covered: 'Camera covered' } as const;
export const PLACE = { side: 'Turn side-on to the camera', front: 'Face the camera', angle: 'Turn a little to one side' } as const;
/** What to expect from the coach, said before you start. */
export const TRUST = { checked: '', counts: ' Counting only for now, with corrections off.', new: ' Less tested on real people so far.' } as const;

/** Depth in words. The number is the joint angle that counts as deep enough. */
export function depthWord(ex: ExerciseId, angle: number): string {
  const [high, mid] = ex === 'pushup' ? [106, 90] : ex === 'lunge' ? [113, 98] : [108, 93];
  const words = ex === 'pushup' ? ['Half way', 'Elbows square', 'Chest low'] : ex === 'lunge' ? ['High', 'Low', 'Knee near the floor'] : ['High', 'Parallel', 'Deep'];
  return words[angle >= high ? 0 : angle >= mid ? 1 : 2];
}
export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
/** One, two and three. */
export const and = (list: (string | number)[]) => (list.length < 2 ? list.join('') : `${list.slice(0, -1).join(', ')} and ${list.at(-1)}`);
export const held = (s: number) => (s >= 60 ? clock(s) : `${s} s`);
/** What you just did better than ever before. */
export function bestText({ ex, kit, measure, value, reps, was, wasReps }: Best): string {
  const name = EXERCISES[ex].name.toLowerCase(), weight = `${value} kg${kit === 'pair' ? ' in each hand' : ''}`;
  if (measure === 'seconds') return `New best: held a ${name} for ${held(value)}. It was ${held(was)}.`;
  if (measure === 'reps') return `New best: ${value} ${many(ex)} in a set. It was ${was}.`;
  return value > was ? `New best: ${name} with ${weight}. It was ${was}.` : `New best: ${reps} ${many(ex)} with ${weight}. It was ${wasReps}.`;
}
export const clock = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}` : String(Math.max(0, Math.ceil(s))));
/** What each choice means for your ears and your screen. */
export const COACH: Record<Mode, string> = { full: 'Counts, corrects and encourages out loud.', numbers: 'Only counts out loud. Corrections stay on screen.', silent: 'No sound. The count and corrections stay on screen.' };
export const HELD: Record<Why, [what: string, why: string]> = { you: ['Paused', ''], nobody: ['Paused', 'I can’t see you. Step back into the picture.'], legs: ['Paused', 'I can’t see your legs. Step back a little.'] };
/** The parts of you the camera check ticks off. */
export const PART: Record<Part, string> = { shoulder: 'Shoulders', elbow: 'Elbows', wrist: 'Hands', hip: 'Hips', knee: 'Knees', ankle: 'Feet' };
