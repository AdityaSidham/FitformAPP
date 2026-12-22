// Checks a coaching line against the set's facts before anyone hears it. Every number has to come from the facts.

const UNITS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen',
  'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const WORD = `(?:${TENS.join('|')})(?:[- ](?:${UNITS.slice(1, 10).join('|')}))?|${[...UNITS].reverse().join('|')}|hundred|half|double|twice|triple`;
const FIND = new RegExp(`\\b(\\d+(?:\\.\\d+)?|(?:${WORD})(?: point (?:${UNITS.slice(0, 10).join('|')}))?)\\b(?:\\s*(%|[a-z]+))?`, 'gi');

export type Kind = 'reps' | 'seconds' | 'percent' | 'sets' | 'other';
export type Allowed = Partial<Record<Kind, number[]>>;
const KIND: [RegExp, Kind][] = [[/^(reps?|squats?|press(es)?|curls?|of)$/, 'reps'], [/^sec(ond)?s?$/, 'seconds'], [/^(%|percent)$/, 'percent'], [/^sets?$/, 'sets']];

const value = (word: string): number => {
  const w = word.toLowerCase();
  if (/^\d/.test(w)) return parseFloat(w);
  const [whole, tenth] = w.split(' point ');
  if (tenth) return value(whole) + UNITS.indexOf(tenth) / 10;
  if (w === 'hundred') return 100;
  if (UNITS.includes(w)) return UNITS.indexOf(w);
  const [ten, unit] = w.split(/[- ]/);
  return (TENS.indexOf(ten) + 2) * 10 + (unit ? UNITS.indexOf(unit) : 0);
};

// Comparisons like these always need a calculation, and the facts never contain one.
const MULTIPLE = /^(half|double|twice|triple)$/i;
// "this one", "one thing", "not one rep": not a measurement.
const NOT_A_COUNT = /\b(not one|(this|that|next|last|first|each|every|good|easy|tough|big|strong|solid|clean) one|one (thing|more|last|at a time|cue|fix|change|focus|goal))\b/gi;

/** Numbers in the line that the facts don't back up. An empty list means the line is safe to say. */
export function unsupported(line: string, allowed: Allowed): string[] {
  const any = Object.values(allowed).flat();
  const bad: string[] = [];
  for (const m of line.replace(/<[^>]+>/g, ' ').replace(NOT_A_COUNT, ' ').matchAll(FIND)) {
    const kind = KIND.find(([r]) => r.test((m[2] ?? '').toLowerCase()))?.[1];
    const ok = kind ? allowed[kind] ?? [] : any;
    if (MULTIPLE.test(m[1]) || !ok.some(n => Math.abs(n - value(m[1])) < 0.051)) bad.push(m[0].trim());
  }
  return bad;
}

/** Things video can't show and the research doesn't settle. The coach never says them. */
export const FORBIDDEN = /\b(injur\w*|prevent\w*|pain\w*|hurt\w*|safe(r|ly|ty)?|danger\w*|risk\w*|joint health|calorie\w*|muscle activation|guarantee\w*|doctor|diagnos\w*)\b/i;
