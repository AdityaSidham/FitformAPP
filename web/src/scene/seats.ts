// Where people sit in the arena: rings of seats that rise away from the platform, with stairs between the blocks.
export const AISLES = 8;
/** The first ring's distance from the platform and its height, and how much each ring adds. Metres. */
export const RINGS = { first: 9.1, step: 0.84, low: 0.55, rise: 0.42, stair: 1.0 };

export interface Seat { x: number; y: number; z: number; /** Which way they look, in radians. */ turn: number; row: number; /** A number of their own from 0 to 1, for everything that differs between people. */ own: number }

/** The seats that are taken: `share` of all of them, the same ones every time. */
export function seats(rows: number, share: number): Seat[] {
  let n = 11; const next = () => (n = (n * 48271) % 2147483647) / 2147483647, out: Seat[] = [], block = (Math.PI * 2) / AISLES;
  for (let row = 0; row < rows; row++) {
    const r = RINGS.first + RINGS.step * row, room = block * r - RINGS.stair - 0.62, many = Math.floor(room / 0.6) + 1;
    for (let b = 0; b < AISLES; b++) for (let i = 0; i < many; i++) {
      const taken = next() < share, own = next(), lean = next() - 0.5, a = b * block + block / 2 + (((i - (many - 1) / 2) * room) / Math.max(1, many - 1) + lean * 0.05) / r;
      if (taken) out.push({ x: Math.sin(a) * r, y: RINGS.low + RINGS.rise * row, z: Math.cos(a) * r, turn: a + Math.PI + lean * 0.3, row, own });
    }
  }
  return out;
}
