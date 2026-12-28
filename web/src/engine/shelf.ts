// Keeps a short film of every rep, so any of them can be shown again. In a long workout the oldest ones lose some of their pictures,
// which nobody notices, because the athlete glides from one to the next.
export class Shelf<T extends { t: number }> {
  private reps = new Map<object, T[]>();
  /** `most` is how many pictures it keeps in all. */
  constructor(private most = 9000) {}
  /** Cuts one rep out of the film. What's kept already stays as it is. */
  put(rep: object, film: T[], start: number, end: number) {
    if (this.reps.has(rep)) return;
    const clip = film.filter(m => m.t > start - 0.25 && m.t < end + 0.2); if (clip.length < 6) return;
    this.reps.set(rep, clip); let n = 0; for (const c of this.reps.values()) n += c.length;
    for (const [r, c] of this.reps) { if (n <= this.most) return; if (r === rep || c.length < 20) continue; const less = c.filter((_, i) => i % 2 === 0 || i === c.length - 1); n -= c.length - less.length; this.reps.set(r, less); }
  }
  get(rep: object | undefined): T[] | null { return (rep && this.reps.get(rep)) ?? null; }
  clear() { this.reps.clear(); }
}
