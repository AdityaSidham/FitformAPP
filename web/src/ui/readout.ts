// What ?test adds to the page: how fast it's running, and a button that saves the movement it tracked.
import type { Frame } from '../engine/geometry';
import type { Person } from '../engine/person';
import type { Hands } from '../hands';
import type { Reading } from '../light';
import type { Tracker } from '../pose';
import { Recorder } from '../recorder';
import type { Stage } from '../scene/stage';

const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);

export class Readout {
  tracker: Tracker | null = null; hands: Hands | null = null;
  private rec = new Recorder(); private box = document.createElement('div'); private lines = [0, 1, 2, 3].map(() => document.createElement('p')); private save = document.createElement('button');
  private since = performance.now(); private before = 0; private gaps: number[] = []; private took: number[] = []; private late: number[] = []; private sees = '';

  constructor(private stage: () => Stage | null) {
    this.box.id = 'readout'; this.save.type = 'button'; this.save.textContent = 'Save movement'; this.save.disabled = true; this.save.onclick = () => void this.download();
    this.box.append(...this.lines, this.save); document.body.append(this.box);
    document.addEventListener('coach', e => { const d = (e as CustomEvent).detail as { type: string; kind: string; demo: boolean; plan: unknown }; if (d.type === 'started') this.rec.start(d.kind, d.demo, d.plan); else this.rec.event(performance.now(), d); });
    this.say();
  }
  /** Call for every picture the stage draws. */
  drawn(now: number) {
    if (this.before) this.gaps.push(now - this.before); this.before = now;
    if (now - this.since < 1000) return;
    const seconds = (now - this.since) / 1000, s = this.stage();
    this.rec.speed.push({ at: Math.round(now), drawn: Math.round(this.gaps.length / seconds), longest: Math.round(Math.max(0, ...this.gaps)), pixels: s?.pixels ?? 0, tracked: Math.round(this.took.length / seconds), tracker: Math.round(mean(this.took)), delay: Math.round(mean(this.late)) });
    this.since = now; this.gaps = []; this.took = []; this.late = []; this.say();
  }
  /** Call for every frame the tracker finishes. `at` is when the picture was taken. */
  tracked(f: Frame | null, at: number, took: number, size: [number, number], person: Person, light: Reading | null) {
    this.took.push(took); this.late.push(performance.now() - at); this.rec.frame(at, f, size);
    this.sees = `${person.state === 'sure' ? person.doubt ? `Sees you, but right now: ${person.doubt}` : 'Sees you' : `Looking for you: ${Math.round(person.sure * 100)}% sure${person.doubt ? `, ${person.doubt}` : ''}`}${light ? `. Light ${Math.round(light.bright)} of 255, grain ${light.grain.toFixed(1)}${light.cleaning ? ', cleaned' : ''}${light.wrong ? `, ${light.wrong}` : ''}` : ''}`;
  }

  private say() {
    const s = this.rec.speed[this.rec.speed.length - 1], t = this.tracker;
    this.lines[0].textContent = s ? `Drawing ${s.drawn} a second, longest gap ${s.longest} ms, ${(s.pixels / 1e6).toFixed(1)} million pixels` : 'Measuring';
    this.lines[1].textContent = !t ? 'Tracker not started' : `Tracker ${t.chip}, ${t.place === 'background' ? 'in the background' : 'on the page'}${s?.tracked ? `: ${s.tracked} a second, ${s.tracker} ms each, ${s.delay} ms behind you` : ''}`;
    const h = this.hands; this.lines[2].textContent = !h ? '' : `Hands ${h.state}${h.looks ? `: ${Math.round(h.usual)} ms each, clear in ${h.clear} of ${h.looks} looks` : ''}`;
    this.lines[3].textContent = this.sees;
    const secs = Math.round(this.rec.seconds); this.save.disabled = secs < 1; this.save.textContent = secs < 1 ? 'Save movement' : `Save movement (${secs} s, no video)`;
  }
  private async download() {
    const gl = document.createElement('canvas').getContext('webgl2'), info = gl?.getExtension('WEBGL_debug_renderer_info'), graphics = gl && info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : 'unknown';
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    const text = JSON.stringify(this.rec.file({ graphics, tracker: this.tracker ? `${this.tracker.chip}, ${this.tracker.place}` : 'none' }));
    const zip = await new Response(new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'))).blob(), a = document.createElement('a');
    a.href = URL.createObjectURL(zip); a.download = `fitform-movement-${new Date().toISOString().slice(0, 16).replace(/[T:]/g, '-')}.json.gz`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  }
}
