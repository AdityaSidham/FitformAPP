// Makes a video of a set: the athlete does it once more, rep after rep, in front of a count as tall as they are. Every picture is drawn by itself and says when it's
// shown, so the video is smooth however slow the device is. It shows the 3D athlete, never the camera's picture, and it's made right here.
import { AudioBufferSource, BufferTarget, CanvasSource, getFirstEncodableAudioCodec, getFirstEncodableVideoCodec, Mp4OutputFormat, Output, QUALITY_HIGH, WebMOutputFormat } from 'mediabunny';
import type { ExerciseId } from './engine/exercises';
import { reel } from './engine/reel';
import { bends, facing, lying, type Moment, type Show } from './scene/show';
import { Digits } from './scene/digits';
import { frame } from './scene/stage';

/** One rep: its film, when it was counted, and what the count said then. `good` is null when nobody judged it. */
export interface Rep { film: Moment[]; end: number; count: number; good: boolean | null }
export interface Order { title: string; weight: string; sum: string; site: string; exercise: ExerciseId; load: Parameters<Show['film']>[2]; reps: Rep[]; /** What the coach says, if they speak at all. */ voice: (line: string, take?: number) => Promise<Said> }
type Said = { audio: AudioBuffer; /** Where the first sound is, in seconds. */ from: number } | null;
/** The room's own colours. */
export interface Paint { ink: string; soft: string; veil: string; lamp: string; bad: string; show: string; read: string }

/** Seconds before the first rep, after the last one, and the most the reps get between them. */
const LEAD = 0.5, TAIL = 2.6, MOST = 12, RATE = 30;
const clamp = (x: number) => Math.min(1, Math.max(0, x)), smooth = (x: number) => { const k = clamp(x); return k * k * (3 - 2 * k); };
/** Pops up a little too big and settles. */
const pop = (x: number) => { const k = clamp(x) - 1; return 1 + 2.7 * k ** 3 + 1.7 * k ** 2; };

/** Draws the video on `to`, which can be on the page, and gives it back as a file. `on` hears how far it is, from 0 to 1. */
export async function makeClip(show: Show, order: Order, paint: Paint, to: HTMLCanvasElement, wide: number, on: (done: number) => void, signal: AbortSignal): Promise<File> {
  const high = wide * 1.25, set = reel(order.reps.map(r => ({ film: r.film, end: r.end })), MOST); if (!set) throw new Error('there is no film of this set');
  const size = { width: wide, height: high, quality: QUALITY_HIGH }, mp4 = (await getFirstEncodableVideoCodec(['avc'], size)) !== null, codec = mp4 ? 'avc' as const : await getFirstEncodableVideoCodec(['vp9', 'vp8'], size); if (!codec) throw new Error('this browser can’t write videos');
  const x = Object.assign(to, { width: wide, height: high }).getContext('2d', { alpha: false })!, output = new Output({ format: mp4 ? new Mp4OutputFormat({ fastStart: 'in-memory' }) : new WebMOutputFormat(), target: new BufferTarget() }), source = new CanvasSource(to, { codec, quality: QUALITY_HIGH });
  const long = LEAD + set.long + TAIL, counts = set.counts.map(c => c + LEAD), spoken = await count(order, counts, long, mp4); if (spoken) output.addAudioTrack(spoken.source);
  output.addVideoTrack(source, { frameRate: RATE }); output.setMetadataTags({ title: `${order.title}. ${order.sum}`, comment: order.site });
  const { stage } = show, bend = new Map(order.reps.filter(r => r.film.length).flatMap(r => { const b = bends(r.film); return r.film.map((m, i) => [m.p, b[i]] as const); }));
  const pictures = Math.round(long * RATE), flat = lying(order.exercise), tall = order.exercise === 'press' || order.exercise === 'jack', mid = facing(set.moments[0].p) + (flat ? 84 : 0), swing = flat ? 22 : 46, digits = new Digits(paint.ink, paint.show, flat ? { tall: 1.7, wide: 2.1 } : tall ? { tall: 2.3, wide: 2.7 } : { tall: 1.95, wide: 2.35 });
  let squash = 0, speed = 0, counted = 0, at = 0;
  try {
    await output.start(); const voice = spoken?.source.add(spoken.audio).then(() => spoken.source.close()); voice?.catch(() => {}); show.film(set.moments, order.exercise, order.load); show.weight.set(order.load, true); show.weight.grip = 1; stage.film({ x: wide, y: high }); stage.quiet = 0; stage.judge(null); show.look('mirror'); digits.write('0'); stage.scene.add(digits.mesh); await stage.warm();
    show.scrub(0); see(0); show.tick(1); // everybody's in place before it starts
    for (let i = 0; i < pictures; ) {
      for (const from = performance.now(); i < pictures && performance.now() - from < 12; i++) {
        signal.throwIfAborted(); const t = i / RATE; draw(t); await source.add(t, 1 / RATE);
      }
      on(i / pictures); await frame();
    }
    await voice; await output.finalize();
  } catch (e) { await output.cancel().catch(() => {}); throw e; }
  finally { digits.dispose(); stage.film(null); }
  const name = [order.title, order.weight].join(' ').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  return new File([output.target.buffer!], `fitform-${name}.${mp4 ? 'mp4' : 'webm'}`, { type: mp4 ? 'video/mp4' : 'video/webm' });

  /** Where it's seen from: it swings slowly past the athlete, and comes a little closer at the end. The count follows most of the way, so it slides along behind them. */
  function see(t: number) {
    const turn = swing * (2 * smooth(t / long) - 1), near = 1 - 0.05 * smooth((t - long + TAIL) / TAIL);
    show.view(flat ? { turn: mid + turn, rise: 9, far: 5.9 * near, look: 0.66, aside: 0, up: 0 } : { turn: mid + turn, rise: 5, far: (tall ? 8.8 : 7.2) * near, look: tall ? 1.16 : 0.92, aside: 0, up: 0 }, true); digits.stand(stage.spot, mid + turn * 0.75, squash);
  }
  function draw(t: number) {
    while (counted < counts.length && counts[counted] <= t) { const r = order.reps[counted++]; stage.react(r.good === false ? 'bad' : 'good', counted === counts.length ? 1 : 0.25); digits.write(String(r.count)); }
    const now = Math.max(0, t - LEAD), m = set!.moments; while (at < m.length - 1 && m[at + 1].t <= now) at++;
    const next = m[Math.min(at + 1, m.length - 1)], between = clamp((now - m[at].t) / Math.max(1e-3, next.t - m[at].t)), bent = now > set!.long ? 0 : bend.get(m[at].p)! * (1 - between) + bend.get(next.p)! * between;
    for (let n = 0; n < 6; n++) { speed += ((bent - squash) * 300 - speed * 22) / (6 * RATE); squash += speed / (6 * RATE); }
    show.scrub(now / set!.long); see(t); show.tick(1 / RATE);
    const p = stage.picture; x.drawImage(p.canvas, p.x, p.y, p.wide, p.tall, 0, 0, wide, high); words(t);
  }
  /** What's written over the picture: the exercise at the top, and a light for every rep below. */
  function words(t: number) {
    const u = wide / 1080, left = 64 * u, over = smooth((t - LEAD - set!.long - 0.15) / 0.3), shade = (y0: number, y1: number, most: number) => { const g = x.createLinearGradient(0, y0 * u, 0, y1 * u); g.addColorStop(0, `rgb(${paint.veil} / ${most})`); g.addColorStop(0.5, `rgb(${paint.veil} / ${most * 0.76})`); g.addColorStop(1, `rgb(${paint.veil} / 0)`); x.fillStyle = g; x.fillRect(0, Math.min(y0, y1) * u, wide, Math.abs(y1 - y0) * u); };
    const line = (text: string, y: number, font: string, colour = paint.ink, most = 952) => { x.font = font; x.fillStyle = colour; const w = x.measureText(text).width, k = Math.min(1, (most * u) / w); x.save(); x.translate(left, y * u); x.scale(k, k); x.fillText(text, 0, 0); x.restore(); return w * k; };
    x.save(); x.textBaseline = 'alphabetic'; shade(0, 300, 0.92); shade(1350, 1010, 0.94);
    line(order.title, 142, `850 semi-expanded ${112 * u}px ${paint.show}`); if (order.weight) line(order.weight, 214, `650 ${54 * u}px ${paint.show}`, paint.soft);
    const n = order.reps.length, gap = Math.min(66, 952 / n), r = Math.min(24, gap * 0.36);
    order.reps.forEach(({ good }, i) => {
      const age = t - counts[i], cx = (64 + r + i * gap) * u, cy = 1202 * u; x.lineWidth = 3 * u; x.strokeStyle = paint.soft; x.beginPath(); x.arc(cx, cy, r * u, 0, 7); x.globalAlpha = 0.55; x.stroke(); x.globalAlpha = 1; if (age < 0) return;
      const k = r * pop(age / 0.36) * u; x.fillStyle = good === false ? paint.bad : paint.lamp; x.beginPath(); x.arc(cx, cy, Math.max(0, k), 0, 7); x.fill();
      if (good === false) { x.strokeStyle = '#fff'; x.lineWidth = 5 * u; const d = k * 0.4; x.beginPath(); x.moveTo(cx - d, cy - d); x.lineTo(cx + d, cy + d); x.moveTo(cx + d, cy - d); x.lineTo(cx - d, cy + d); x.stroke(); }
    });
    x.globalAlpha = over; line(order.sum, 1154, `850 semi-expanded ${60 * u}px ${paint.show}`); x.globalAlpha = 1;
    const brand = line('FitForm', 1290, `850 semi-expanded ${40 * u}px ${paint.show}`); x.save(); x.translate(brand + 26 * u, 0); line(order.site, 1290, `400 ${32 * u}px ${paint.read}`, paint.soft, 700); x.restore(); x.restore();
  }
}

/** The coach counting along: every number when its rep counts, cut short when the next one comes, and a last word. Null when they're silent or this browser can't write sound. */
async function count(order: Order, counts: number[], long: number, mp4: boolean) {
  const codec = await getFirstEncodableAudioCodec(mp4 ? ['aac'] : ['opus'], { numberOfChannels: 1, sampleRate: 48000, quality: QUALITY_HIGH }); if (!codec) return null;
  const fresh = order.reps.map((r, i) => r.count > (order.reps[i - 1]?.count ?? 0)), said = await Promise.all([...order.reps.map((r, i) => (fresh[i] ? order.voice(`count.${r.count}`) : null)), order.voice('set.done', 1)]); if (!said.some(Boolean)) return null;
  const all = new OfflineAudioContext(1, Math.ceil(long * 48000), 48000), when = [...counts, counts[counts.length - 1] + 0.85];
  said.forEach((s, i) => {
    if (!s) return; const n = all.createBufferSource(), g = all.createGain(), until = when.find((_, k) => k > i && said[k]); n.buffer = s.audio; n.connect(g).connect(all.destination); n.start(when[i], s.from);
    if (until !== undefined) { g.gain.setValueAtTime(1, Math.max(when[i], until - 0.04)); g.gain.linearRampToValueAtTime(0, until); }
  });
  return { source: new AudioBufferSource({ codec, quality: QUALITY_HIGH }), audio: await all.startRendering() };
}
