// The opening: a loaded bar drops onto the headline, the letters take the weight, and the athlete picks it up.
import { Quaternion, Vector3 } from 'three';
import type { Show } from './show';

const HALF = 0.665; // half the bar between the plates, in metres
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x)), ease = (k: number) => { const x = clamp(k, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10); };
/** Seconds: the bar lets go, the athlete takes it, and it's over. */
const DROP = 0.55, LIFT = 1.95, CARRY = 0.85, END = 4.6;

/** Runs over the headline. `line` is its first row of letters, with a marker element on the baseline. Resolves when it's done or skipped. */
export function opening(show: Show, title: HTMLElement, line: HTMLElement, onHall: () => void): { done: Promise<void>; skip(): void } {
  const { stage } = show, cam = stage.camera, base = line.querySelector<HTMLElement>('i')!, letters = document.createElement('canvas').getContext('2d')!;
  let t = 0, squash = 0, speed = 0, target = 0, hit = false, hall = false, resolve!: () => void, over = false, from: { at: Vector3; turn: Quaternion; size: number } | null = null, fall = 1.1, fallSpeed = 0;
  const done = new Promise<void>(r => { resolve = r; });
  const put = (s: number) => title.style.setProperty('--squash', s.toFixed(3));
  const finish = () => { if (over) return; over = true; put(0); show.script = null; show.catchBar(); if (!hall) onHall(); resolve(); };

  // The room the letters need when they're flattest, so the plates never cut into them.
  const small = innerWidth <= 760; // on a phone the words fill the screen, so the plates stand behind their ends
  put(0.8); const left = small ? 40 : line.getBoundingClientRect().left - 30, right = small ? innerWidth - 40 : Math.max(...[...title.children].map(l => l.getBoundingClientRect().right)) + 14; put(0);

  /** The bar resting on top of the letters, seen exactly where they are on screen. */
  const rest = (above: number) => {
    const style = getComputedStyle(line); letters.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const cap = letters.measureText('T').actualBoundingBoxAscent, tall = line.getBoundingClientRect().height / Math.max(1, line.offsetHeight), top = base.getBoundingClientRect().bottom - cap * tall;
    const size = stage.size, focal = size.y / 2 / Math.tan((cam.fov * Math.PI) / 360), ahead = cam.getWorldDirection(new Vector3());
    const ray = (x: number, y: number) => { const p = new Vector3((x / size.x) * 2 - 1, 1 - (y / size.y) * 2, 0.5).unproject(cam).sub(cam.position); return p.multiplyScalar(1 / p.dot(ahead)); };
    let far = (2 * HALF * focal) / (right - left), k = 1; // where a life-size bar looks as wide as the words
    const way = ray((left + right) / 2, top);
    if (cam.position.y + way.y * far < 0.5) k = clamp((cam.position.y - 0.5) / Math.max(1e-3, -way.y) / far, 0.25, 1); // nearer and smaller, so the floor doesn't hide it
    far *= k;
    const at = cam.position.clone().addScaledVector(way, far).add(new Vector3(0, 0.016 * k + above * k, 0));
    const across = new Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
    return { at, turn: new Quaternion().setFromUnitVectors(new Vector3(1, 0, 0), across), size: k };
  };

  show.script = dt => {
    const step = Math.min(dt, 0.05); t += step;
    // The letters are a spring under the weight.
    for (let i = 0; i < 4; i++) { speed += ((target - squash) * 190 - speed * 13) * (step / 4); squash += speed * (step / 4); }
    if (t < LIFT) {
      if (t > DROP && !hit) { fallSpeed += 11 * step; fall -= fallSpeed * step; if (fall <= 0) { fall = 0; hit = true; target = 0.62; speed = 9; const b = rest(0); stage.puff(b.at, 1.1 * b.size); stage.shake(0.035); } }
      const b = rest(Math.max(0, fall)); show.placeBar(b.at, b.turn, b.size); from = b;
    } else {
      const k = (t - LIFT) / CARRY; target = 0;
      if (!hall && k > 0.05) { hall = true; onHall(); }
      if (k < 1 && from) {
        const to = show.held[0] ?? from, e = ease(k), at = from.at.clone().lerp(to.at, e); at.y += Math.sin(Math.PI * e) * 0.3;
        show.weight.grip = Math.max(show.weight.grip, k * 1.02); // the hands come up to meet it
        show.placeBar(at, from.turn.clone().slerp(to.turn, e), from.size + (1 - from.size) * e);
      } else { show.catchBar(); const to = show.held[0]; if (to) show.placeBar(to.at, to.turn, 1); if (t > LIFT + CARRY + 0.1) target = show.effort * 0.5; }
    }
    put(squash);
    if (t < END) return true;
    finish(); return false;
  };
  return { done, skip: finish };
}
