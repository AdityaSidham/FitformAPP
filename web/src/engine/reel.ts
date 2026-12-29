// A whole set as one short film: every rep right after the one before, so there's no waiting in between.

/** One rep's film, and when the rep was counted. */
export interface Take<P> { film: { t: number; p: P }[]; end: number }
export interface Reel<P> { moments: { t: number; p: P }[]; /** When each rep counts, in seconds from the start. */ counts: number[]; long: number }

/** The time from one rep's last picture to the next one's first, which is all the time the body has to get there. */
const CUT = 1 / 30;

/** Joins the reps of a set. The first and the last play as fast as they were done, and so do the others unless it would get longer than `most` seconds: then those go by faster. */
export function reel<P>(takes: Take<P>[], most = 12): Reel<P> | null {
  let seen = -Infinity;
  const reps = takes.map(({ film, end }) => { const own = film.filter(m => m.t > seen); if (own.length < 2) return null; seen = own[own.length - 1].t; return { own, end, long: seen - own[0].t }; }), filmed = reps.filter(r => r !== null); if (!filmed.length) return null;
  const sum = (list: { long: number }[]) => list.reduce((n, r) => n + r.long, 0), last = filmed[filmed.length - 1], room = most - CUT * (filmed.length - 1), all = sum(filmed), outer = filmed.length > 2 ? sum([filmed[0], last]) : all;
  // How much faster than it was. The first and the last rep get half of the time at most.
  const kept = Math.min(outer, room / 2), even = Math.max(1, all / room); let [ends, middle] = all <= room ? [1, 1] : [outer / kept, (all - outer) / (room - kept)]; if (filmed.length < 3 || middle < ends) ends = middle = even;
  const moments: Reel<P>['moments'] = []; let from = 0;
  const counts = reps.map(r => {
    if (!r) return from; const { own, end, long } = r, fast = r === filmed[0] || r === last ? ends : middle, when = (t: number) => from + Math.min(long, Math.max(0, t - own[0].t)) / fast;
    for (const m of own) moments.push({ t: when(m.t), p: m.p }); const counted = when(end); from = when(Infinity) + CUT; return counted;
  });
  const long = moments[moments.length - 1].t; return { moments, counts: counts.map(c => Math.min(c, long)), long };
}
