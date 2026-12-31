// The stage: the camera, the lights that follow the athlete, and the two rooms around them.
// Changing room sends a ring of the new one outward from the athlete's feet while the lights go down and come back up.
import {
  type Object3D,
  BackSide, BufferAttribute, BufferGeometry, CanvasTexture, Color, CylinderGeometry, DirectionalLight, Group, HemisphereLight, LinearFilter, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  NeutralToneMapping, PCFShadowMap, PerspectiveCamera, PMREMGenerator, PlaneGeometry, Points, Scene, ShaderMaterial, SphereGeometry, SpotLight, SRGBColorSpace, Vector2, Vector3, Vector4, WebGLRenderer, WebGLRenderTarget, type Texture,
} from 'three';
import { Arena, type Tone } from './arena';
import { DEPTH } from './athlete';
import { Gym } from './gym';
import { BLOBS, fresh, type Place, type Room, type Shared } from './rooms';
import { beam, panes } from './sun';

export type { Room };
/** Where to look from. Angles in degrees: `turn` 0 is the athlete's front and 90 their left side. It looks at a point `look` metres up, over `x` and `z` on the floor. `aside` slides the picture right, as a share of the screen. */
export interface View { turn: number; rise: number; far: number; look: number; aside: number; up: number; x: number; z: number }
export type Quality = 'high' | 'low';

const WAVE = 0.95;
/** The lights on the athlete. The key light is a lamp over the platform in the hall, and the sun in the studio. */
const LIGHT = {
  hall: { key: 175, from: new Vector3(-1.9, 5.7, 3.9), to: new Vector3(0, 0.85, 0), colour: '#fff4e4', angle: 0.42, soft: 0.6, fade: 1.6, near: 2, far: 14, blur: 5, rim: 1.7, rimColour: '#d5e2f2', sky: 0.5, env: 0.5, exposure: 1.0, back: '#07090a' },
  studio: { key: beam.power, from: beam.from, to: beam.to, colour: '#fff0da', angle: beam.angle, soft: 0.02, fade: 0, near: beam.near, far: beam.far, blur: 4, rim: 0.3, rimColour: '#ffffff', sky: 0, env: 1.2, exposure: 1.0, back: '#dfe3e2' },
};
const spring = (now: number, to: number, speed: number, dt: number) => to + (now - to) * Math.exp(-speed * dt);

/** Waits for the next picture, so the page can do its own things in between. */
export const frame = () => new Promise<void>(r => { requestAnimationFrame(() => { r(); }); });
function canvas(size: number, draw: (x: CanvasRenderingContext2D, s: number) => void): CanvasTexture {
  const c = Object.assign(document.createElement('canvas'), { width: size, height: size });
  draw(c.getContext('2d')!, size);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.minFilter = LinearFilter; t.generateMipmaps = false;
  return t;
}
/** Blurs a picture by drawing it over itself, a little moved each time. Safari has no blur of its own here. Each time takes a few milliseconds without a graphics card, so the page gets its turn after every fourth. */
async function soften(x: CanvasRenderingContext2D, by: number, turn: () => Promise<void>) {
  const from = Object.assign(document.createElement('canvas'), { width: x.canvas.width, height: x.canvas.height }); from.getContext('2d')!.drawImage(x.canvas, 0, 0);
  for (let i = 0; i < 28; i++) { if (i % 4 === 0) await turn(); const a = i * 2.4, r = by * Math.sqrt(i / 28); x.globalAlpha = 1 / (i + 1); x.drawImage(from, Math.cos(a) * r, Math.sin(a) * r); }
  x.globalAlpha = 1;
}
/** What the key light shines through: a soft round lamp in the hall, and tall windows in the studio. */
const lamp = () => canvas(256, (x, s) => { const g = x.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2); g.addColorStop(0, '#fff'); g.addColorStop(0.42, '#eee'); g.addColorStop(0.75, '#555'); g.addColorStop(1, '#000'); x.fillStyle = g; x.fillRect(0, 0, s, s); });
async function windows(turn: () => Promise<void>) {
  const t = canvas(1024, (x, s) => { x.fillStyle = '#000'; x.fillRect(0, 0, s, s); x.fillStyle = '#fff'; for (const pane of panes(beam)) { x.beginPath(); for (const [u, v] of pane) x.lineTo(u * s, (1 - v) * s); x.fill(); } });
  await soften((t.image as HTMLCanvasElement).getContext('2d')!, 6, turn); fresh.push(t); return t;
}

export class Stage {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(27, 1, 0.1, 60);
  readonly renderer: WebGLRenderer;
  /** Everything that stands on the floor. */
  readonly floor = new Group();
  room: Room = 'hall';
  /** The room whose light is on. While the rooms change it follows a moment later, in the dark. */
  lamp: Room | null = null;
  get changing() { return this.wave < 1 || (this.next ?? this.room) !== this.room; }
  private view: View = { turn: 24, rise: 7, far: 5.6, look: 0.98, aside: 0, up: 0, x: 0, z: 0 };
  private goal: View = { ...this.view };
  private wave = 1; private from: Room = 'hall'; private clock = 0; private next: Room | null = null;
  private places: Partial<Record<Room, Place>> = {}; private arriving: Partial<Record<Room, Promise<void>>> = {};
  private u: Shared = { uRing: { value: 99 }, uBlobs: { value: Array.from({ length: BLOBS }, () => new Vector4(0, -9, 0, 0)) }, uTime: { value: 0 } };
  private key = new SpotLight('#fff', 1, 0, 0.42, 0.6, 1.6);
  private rims = [new DirectionalLight(), new DirectionalLight()];
  private sky = new HemisphereLight('#f3f8ff', '#8d8a84', 1);
  private gobo: Partial<Record<Room, Texture>> = { hall: lamp() }; private env: Partial<Record<Room, Texture>> = {};
  private dust: Points; private lamps: Mesh[] = []; private lit = false; private board = new Group();
  /** Pixels drawn for each point on the page. It moves up and down to keep the picture smooth. */
  private ratio = 1; private pace = new Pace(); private known = remembered.get(); private told = 0;
  /** The most it can go up to here, and what the canvas needs room for. */
  private top = 1; private most = 1;
  /** The canvas's size in pixels, and what's drawn on. */
  private has = new Vector2(1, 1); private part: Part = part(this.has, 1, this.has);
  /** How many pixels a metre takes up at a distance of one metre. */
  private metre = 1;
  /** Makes what shiny things reflect. One for both rooms, so its own shaders are only built once. */
  private mirror: PMREMGenerator;

  constructor(canvasEl: HTMLCanvasElement, readonly quality: Quality = 'high', private sharp = false, private still = false) {
    this.renderer = new WebGLRenderer({ canvas: canvasEl, antialias: true, powerPreference: 'high-performance' }); this.renderer.debug.checkShaderErrors = import.meta.env.DEV; // asking whether each one worked makes the page wait for the graphics card
    this.renderer.toneMapping = NeutralToneMapping; this.mirror = new PMREMGenerator(this.renderer);
    this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = PCFShadowMap;
    this.scene.background = new Color();

    this.key.castShadow = true; this.key.shadow.mapSize.setScalar(quality === 'high' ? 2048 : 1024); this.key.shadow.bias = -0.0004; this.key.shadow.normalBias = 0.03;
    this.rims[0].position.set(3.4, 3.2, -4.2); this.rims[1].position.set(-3.8, 2.6, -3.6);
    this.scene.add(this.key, this.key.target, ...this.rims, this.sky, this.floor, (this.dust = this.motes())); for (const l of [this.key, ...this.rims, this.sky]) l.layers.enable(1); // `unseen` draws in there
    this.referees(); this.settle();
  }

  /** Less motion: the sign stands still and nobody jumps up. */
  set calm(on: boolean) { this.still = on; this.hall.calm = on; }

  /** The room, made the first time it's needed. */
  private place(room: Room): Place {
    const sharp = Math.min(8, this.renderer.capabilities.getMaxAnisotropy()), high = this.quality === 'high';
    const make = () => { if (room === 'studio') return new Gym(this.u, sharp); const hall = new Arena(this.u, sharp, high ? { rows: 9, share: 0.86 } : { rows: 6, share: 0.6 }, this.still); hall.scale(this.metre); return hall; };
    return (this.places[room] ??= this.arrive(room, make()));
  }
  private get hall() { return this.place('hall') as Arena; }
  private arrive(room: Room, p: Place) {
    this.scene.add(p.group);
    this.arriving[room] = (async () => {
      if (room === 'hall') { await this.rest(); this.env.hall = await this.reflections(); await this.rest(); this.lamp = null; this.settle(); }
      await p.ready; if (room === 'studio') this.gobo.studio = await windows(this.turn); await this.warm(room === 'studio' ? this.turn : this.rest); if (room === 'studio') await this.look();
    })();
    return p;
  }
  /** Gets a room ready, light and all, so that entering it never waits. The studio waits until nothing moves. */
  async prepare(room: Room) { if (!this.places[room]) while (this.busy()) await frame(); this.place(room); await this.arriving[room]; }
  /** Whether something moves on the page that more work would hold up. */
  busy = () => false;
  /** Whether something was prepared since the last picture. Then the time it took says nothing about the drawing. */
  private worked = false;
  /** After each bit of work: waits for the next picture. */
  private rest = async () => { this.worked = true; await frame(); };
  /** The same for what can wait: it goes on once nothing moves any more. */
  private turn = async () => { await this.rest(); while (this.busy()) await frame(); };
  /** Takes in the studio from where the athlete stands, so they and the weight reflect the room they're in. */
  private async look() {
    const { renderer, scene, camera, mirror } = this, nowhere = new WebGLRenderTarget(1, 1); // a picture that isn't for the screen has shaders of its own
    await this.inside(() => { renderer.setRenderTarget(nowhere); const ready = renderer.compileAsync(this.places.studio!.group, camera, scene); renderer.setRenderTarget(null); return ready; }); await this.ask(this.turn);
    for (const one of [...this.places.studio!.group.children]) { await this.turn(); this.inside(() => { this.unseen(one, nowhere); }); }
    await this.through(); await this.turn(); nowhere.dispose();
    this.env.studio = this.inside(() => mirror.fromScene(scene, 0, 0.1, 40, { position: new Vector3(0, 1.2, 0) }).texture); mirror.dispose();
  }
  /** Does something while there's only the studio, whatever is on screen. */
  private inside<T>(see: () => T): T {
    const hidden = [this.floor, this.dust, this.board, ...Object.values(this.places).map(p => p.group)].filter(o => o.visible), was = this.scene.environment, room = this.room, wave = this.wave, ring = this.u.uRing.value;
    this.u.uRing.value = 99; this.light('studio', 1); hidden.forEach(o => { o.visible = false; }); this.scene.environment = null; this.places.studio!.show(1, 1); // the light brings the room on screen back, so hiding that comes after it
    const got = see();
    this.places.studio!.show(0, 0); hidden.forEach(o => { o.visible = true; }); this.scene.environment = was; this.lamp = null; this.u.uRing.value = ring; this.wave = wave; this.light(room, 1); return got;
  }

  /** What shiny things reflect in the hall: strips of light. */
  private async reflections(): Promise<Texture> {
    const { renderer } = this, nowhere = new WebGLRenderTarget(1, 1), s = new Scene(), panel = (w: number, h: number, x: number, y: number, z: number, k: number) => { const m = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ color: new Color(k, k, k), side: 2 })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m); };
    s.add(new Mesh(new SphereGeometry(9, 24, 16), new MeshBasicMaterial({ color: '#1a2024', side: BackSide }))); panel(1.1, 7, -3.5, 5, 1, 9); panel(1.1, 7, 3.5, 5, 1, 7); panel(6, 0.5, 0, 2, -7, 3);
    renderer.setRenderTarget(nowhere); const ready = renderer.compileAsync(s, this.camera); renderer.setRenderTarget(null); await ready; await this.ask(); nowhere.dispose();
    return this.mirror.fromScene(s, 0.03).texture;
  }

  /** Chalk hanging in the air, and the puff when a bar lands. */
  private motes(): Points {
    const n = this.quality === 'high' ? 420 : 160, at = new Float32Array(n * 3), kind = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { at.set([(Math.random() - 0.5) * 5, Math.random() * 3.2, (Math.random() - 0.5) * 4], i * 3); kind.set([Math.random(), Math.random(), i < n * 0.4 ? 0 : 1], i * 3); }
    const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(at, 3)); g.setAttribute('kind', new BufferAttribute(kind, 3));
    const m = new ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { uTime: this.u.uTime, uPuff: { value: 99 }, uAt: { value: new Vector3() }, uWide: { value: 0.9 }, uSize: { value: 1 }, uInk: { value: 1 }, uSun: { value: null as Texture | null }, uSunAt: { value: new Matrix4() } },
      vertexShader: /* glsl */`float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); }
        attribute vec3 kind; uniform float uTime, uPuff, uWide, uSize; uniform vec3 uAt; uniform sampler2D uSun; uniform mat4 uSunAt; varying float vA;
        void main() { vec3 p = position; float s = .0045;
          if (kind.z < .5) { p.y = mod(p.y + uTime * (.02 + kind.x * .03), 3.2); p.x += sin(uTime * .3 + kind.y * 40.) * .12; vec4 q = uSunAt * vec4(p, 1.); vA = .6 * kind.y * smoothstep(0., .4, p.y) * ss(3.2, 2.4, p.y) * textureLod(uSun, q.xy / q.w, 0.).r; } // only where the light is
          else { float a = kind.y * 6.283, side = kind.x < .5 ? -1. : 1., k = 1. - exp(-uPuff * 3.2); vec3 go = vec3(cos(a) * .55, abs(sin(kind.x * 91.)) * .55, sin(a) * .55) * (.35 + kind.x);
            p = uAt + vec3(side * uWide, .02, 0.) + go * k + vec3(0., -.05 * uPuff * uPuff, 0.); s = .012 + .03 * k; vA = .34 * ss(1.7, 0., uPuff) * step(uPuff, 2.); }
          vec4 v = modelViewMatrix * vec4(p, 1.); gl_Position = projectionMatrix * v; gl_PointSize = s * uSize / -v.z; }`,
      fragmentShader: 'float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); } uniform float uInk; varying float vA; void main() { float d = length(gl_PointCoord - .5) * 2.; float a = vA * ss(1., .1, d); if (a < .004) discard; gl_FragColor = vec4(vec3(.95) , a * uInk); }',
    });
    const p = new Points(g, m); p.frustumCulled = false; p.renderOrder = 6;
    return p;
  }

  /** The three referee lamps. They hang over the far side of the platform. */
  private referees() {
    const box = new Mesh(new CylinderGeometry(0.2, 0.2, 1.5, 32, 1), new MeshStandardMaterial({ color: '#161b1e', roughness: 0.6 }));
    box.rotation.z = Math.PI / 2; box.scale.set(1, 1, 0.4); this.board.add(box);
    for (const x of [-0.46, 0, 0.46]) {
      const lamp = new Mesh(new CylinderGeometry(0.14, 0.14, 0.02, 48), new MeshStandardMaterial({ color: '#2b3338', roughness: 0.35, emissive: '#000' }));
      lamp.rotation.x = Math.PI / 2; lamp.position.set(x, 0, 0.085); this.board.add(lamp); this.lamps.push(lamp);
    }
    for (const x of [-0.6, 0.6]) { const rope = new Mesh(new CylinderGeometry(0.006, 0.006, 5, 6), box.material); rope.position.set(x, 2.6, 0); this.board.add(rope); }
    this.scene.add(this.board);
  }
  /** Pulls the lamps up out of the way, or lets them down again. */
  hang(on: boolean, quick = false) { this.hung = on; if (quick) this.pulled = on ? 0 : 1; }
  private hung = true; private pulled = 0;
  /** Lights the lamps: true is white, false is red, null is off. */
  judge(calls: (boolean | null)[] | null) {
    this.lit = !!calls; this.board.visible = this.lit && this.room === 'hall';
    if (!calls) return;
    this.lamps.forEach((l, i) => { const c = calls[i] ?? null, m = l.material as MeshStandardMaterial; m.emissive.set(c === null ? '#000' : c ? '#ffffff' : '#e00914'); m.emissiveIntensity = c === null ? 0 : c ? 1.5 : 1; m.color.set(c === null ? '#2b3338' : '#000'); });
  }

  /** Changes room. `quick` skips the ring. */
  enter(room: Room, quick = false) {
    this.next = room; if (room === this.room) return;
    const go = () => {
      if (this.next !== room || this.room === room) return;
      this.from = this.room; this.room = room; this.wave = quick ? 1 : 0; if (quick) this.settle();
    };
    if (this.env[room]) go(); else void this.prepare(room).then(go); // it's still on its way
  }
  /** Changes what the sign round the arena says. `ahead` starts the writing further right, because it runs to the left. */
  sign(text: string, quiet?: number, ahead?: number) { this.hall.write(text); if (quiet !== undefined) this.quiet = quiet; if (ahead !== undefined) this.hall.ahead = ahead; }
  /** Keeps the sign dark on the left, where the words are, up to this share of the screen. */
  set quiet(share: number) { this.hall.quiet = share; }
  /** The arena answers a rep: the sign lights up, and people get on their feet. */
  react(tone: Tone, cheer = 0) { this.hall.react(tone, cheer); }
  puff(at = new Vector3(), wide = 0.85) { const u = (this.dust.material as ShaderMaterial).uniforms; u.uPuff.value = 0; u.uAt.value.copy(at); u.uWide.value = wide; }

  private box = new Vector2(1, 1);
  /** The size of the picture on the page. */
  get size() { return this.box.clone(); }
  private jolt = 0;
  /** A knock, in metres. It dies away by itself. */
  shake(by: number) { this.jolt = by; }
  /** How quickly the view glides to where it should be. */
  glide = 3.4;
  /** How many pixels are drawn for each of the page's. */
  get fine() { return this.part.wide / this.box.x; }
  /** Where the view is now, in degrees around the body. */
  get heading() { return this.view.turn; }
  /** The spot on the floor it's looking at. */
  get spot() { const { x, z } = this.view; return { x, z }; }
  /** Moves the view. It glides there unless `quick`. */
  see(view: Partial<View>, quick = false) { Object.assign(this.goal, view); if (quick) Object.assign(this.view, this.goal); }
  /** Dark spots where the body and the weight touch the floor. */
  ground(spots: [Vector3, number][]) { this.u.uBlobs.value.forEach((b, i) => { const s = spots[i]; if (s) b.set(s[0].x, s[0].y, s[0].z, s[1]); else b.set(0, -9, 0, 0); }); }

  private settle() { this.wave = 1; this.light(this.room, 1); }
  /** How far the light is up, from nearly nothing to all of it. The opening starts in the dark. */
  dim(k: number) { const l = LIGHT[this.room]; this.light(this.room, k); this.sky.intensity = l.sky * (0.02 + 0.98 * k); this.scene.environmentIntensity = l.env * (0.05 + 0.95 * k); }
  private light(room: Room, k: number) {
    const l = LIGHT[room], key = this.key;
    if (this.lamp !== room) {
      this.lamp = room; this.scene.environment = this.env[room] ?? this.env.hall ?? null; key.map = this.gobo[room]!; key.position.copy(l.from); key.target.position.copy(l.to); key.color.set(l.colour);
      key.angle = l.angle; key.penumbra = l.soft; key.decay = l.fade; key.shadow.radius = l.blur; key.shadow.camera.near = l.near; key.shadow.camera.far = l.far; key.shadow.camera.updateProjectionMatrix(); DEPTH.value = (l.near * l.far) / (l.far - l.near);
      this.rims.forEach(r => r.color.set(l.rimColour));
    }
    key.intensity = l.key * k; this.rims[0].intensity = l.rim * k; this.rims[1].intensity = l.rim * 0.7 * k; this.sky.intensity = l.sky * (0.25 + 0.75 * k);
    this.scene.environmentIntensity = l.env * (0.3 + 0.7 * k); this.renderer.toneMappingExposure = l.exposure;
    (this.scene.background as Color).set(l.back).multiplyScalar(0.3 + 0.7 * k);
    const waving = this.wave < 1, lit = 0.12 + 0.88 * k;
    for (const r of ['hall', 'studio'] as Room[]) this.places[r]?.show(r === this.room ? 1 : waving && r === this.from ? -1 : 0, lit);
    this.board.visible = room === 'hall' && this.lit;
    const u = (this.dust.material as ShaderMaterial).uniforms; u.uInk.value = room === 'hall' ? 1 : 1.5; u.uSun.value = key.map; u.uSunAt.value = key.shadow.matrix;
  }

  /** Fits the picture to its place on the page. */
  resize(w: number, h: number) {
    if (this.page) { this.page = { x: w, y: h }; return; }
    const moved = this.box.x !== w || this.box.y !== h, { first, top } = startWith({ x: w, y: h }, devicePixelRatio, this.quality === 'low'); this.top = this.sharp ? devicePixelRatio : top; this.box.set(w, h); this.camera.aspect = w / h;
    this.ratio = this.most = this.sharp ? this.top : this.pace.fit(first, top, this.known && Math.sqrt(this.known / (w * h)));
    if (!this.clock || this.sharp) this.grow(); else this.fit();
    if (this.clock && moved) this.draw(0);
    void this.refit();
  }
  /** How big the picture on the page was before a video took over. */
  private page: Size | null = null;
  /** For a video: from now on every picture has exactly this many pixels, and the page shouldn't show them. Null goes back to the page's own. */
  film(size: Size | null) {
    if (!size) { const was = this.page; this.page = null; if (was) this.resize(was.x, was.y); return; }
    const { has, box } = this, x = Math.max(has.x, size.x), y = Math.max(has.y, size.y); this.page ??= this.size; box.set(size.x, size.y); this.camera.aspect = size.x / size.y; this.ratio = 1;
    if (x !== has.x || y !== has.y) { has.set(x, y); this.renderer.setSize(x, y, false); } this.fit();
  }
  /** Where on the canvas the last picture is. It's only there until the browser shows it. */
  get picture() { const { wide, tall } = this.part; return { canvas: this.renderer.domElement, x: 0, y: this.has.y - tall, wide, tall }; }
  /** Draws on as much of the canvas as the picture should have. */
  private fit() {
    const { renderer, has } = this, p = (this.part = part(this.box, this.ratio, has)), { style } = renderer.domElement, whole = p.wide === has.x && p.tall === has.y;
    renderer.setViewport(0, 0, p.wide, p.tall); style.width = whole ? '' : `${p.w}px`; style.height = whole ? '' : `${p.h}px`;
    const metre = p.tall / Math.tan((this.camera.fov * Math.PI) / 360) / 2; (this.dust.material as ShaderMaterial).uniforms.uSize.value = this.metre = metre; (this.places.hall as Arena | undefined)?.scale(metre);
  }
  private fitting = false;
  /** Makes the canvas bigger when the graphics card is free. The browser waits for the card then, and that takes long while the body tracker reads from it. */
  private async refit() {
    if (this.fitting || !this.part.short) return; this.fitting = true; await this.through(Infinity); this.fitting = false;
    if (this.part.short) { this.grow(); this.draw(0); } // a canvas goes blank when its size changes, so it's drawn again before anybody can see that
  }
  /** Gives the canvas the size that's just right. */
  private grow() { const { x, y } = canvasFor(this.box, this.most); if (x !== this.has.x || y !== this.has.y) { this.has.set(x, y); this.renderer.setSize(x, y, false); } this.fit(); }

  /** Gets everything ready to draw while the page stays responsive: the shaders beside the page, and the rest in small steps, a few milliseconds each time it's its `turn`. */
  async warm(turn = this.rest) {
    const hidden: Object3D[] = []; this.scene.traverse(o => { if (!o.visible) { hidden.push(o); o.visible = true; } }); const ready = this.renderer.compileAsync(this.scene, this.camera); hidden.forEach(o => { o.visible = false; });
    const pictures = async () => { for (let t; (t = fresh.shift()); ) { this.renderer.initTexture(t); await this.through(); await turn(); } }; // one after the other: the page would have to wait if the one before weren't done
    await turn(); await pictures(); await ready; await this.ask(turn); let from = performance.now(); const pause = async () => { if (performance.now() - from > 5) { await turn(); from = performance.now(); } };
    const things: Object3D[] = []; this.scene.traverse(o => { if (((o as Mesh).isMesh || (o as Points).isPoints) && !this.given.has(o)) { this.given.add(o); things.push(o); } });
    const nowhere = Object.assign(new WebGLRenderTarget(1, 1, { colorSpace: SRGBColorSpace }), { isXRRenderTarget: true }); // this makes it use the screen's own shaders
    for (const one of things) { await pictures(); this.unseen(one, nowhere); await pause(); }
    nowhere.dispose();
  }
  /** Asks the graphics card about every shader. The first question about one waits for everything given to the card before it, so it's not left for the middle of a drawing. */
  private async ask(turn = this.rest) {
    await this.through(); let from = performance.now();
    for (const p of [...(this.renderer.info.programs ?? [])]) { p.getUniforms(); p.getAttributes(); if (performance.now() - from > 5) { await turn(); from = performance.now(); } }
  }
  /** Waits until the graphics card is through with what it was given. Asking it anything before that would hold up the page. Somebody waits for the first picture, so that one doesn't wait for long. */
  private async through(most = this.clock ? 2000 : 150) {
    const gl = this.renderer.getContext() as WebGL2RenderingContext, sign = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), until = performance.now() + most; gl.flush();
    do await this.rest(); while (sign && performance.now() < until && gl.getSyncParameter(sign, gl.SYNC_STATUS) === gl.UNSIGNALED);
    gl.deleteSync(sign);
  }
  /** What the graphics card already has. */
  private given = new WeakSet<Object3D>();
  /** Draws one thing where nobody sees it, shadow and all, so it's on the graphics card before it's needed. */
  private unseen(one: Object3D, to: WebGLRenderTarget) {
    const { renderer, scene, camera } = this, hidden: Object3D[] = [], culled = one.frustumCulled;
    for (let o: Object3D | null = one; o; o = o.parent) if (!o.visible) { hidden.push(o); o.visible = true; }
    one.frustumCulled = false; one.layers.enable(1); camera.layers.set(1); renderer.setRenderTarget(to);
    try { renderer.render(scene, camera); }
    finally { renderer.setRenderTarget(null); camera.layers.set(0); one.layers.disable(1); one.frustumCulled = culled; hidden.forEach(o => { o.visible = false; }); }
  }

  /** Whether it's worth drawing every picture of a fast screen while the page moves. */
  get quick() { return this.quality === 'high' && this.pace.quick; }
  /** Draws one frame, `dt` seconds on. `took` is how long the last one really took, when that was too long for one step. `quick` when they come one right after the other, because the page moves. */
  draw(dt: number, took = dt, quick = false) {
    const v = this.view, g = this.goal, k = Math.min(dt, 0.1);
    this.clock += dt; this.u.uTime.value = this.clock;
    let turn = (g.turn - v.turn) % 360; if (turn > 180) turn -= 360; if (turn < -180) turn += 360;
    v.turn += turn * (1 - Math.exp(-this.glide * k));
    for (const key of ['rise', 'far', 'look', 'aside', 'up', 'x', 'z'] as const) v[key] = spring(v[key], g[key], this.glide, k);

    if (this.wave < 1) {
      this.wave = Math.min(1, this.wave + k / WAVE);
      const w = this.wave, dark = w < 0.3 ? 1 - w / 0.3 : Math.min(1, (w - 0.38) / 0.4);
      this.light(w < 0.34 ? this.from : this.room, Math.max(0.05, dark));
    }
    for (const p of Object.values(this.places)) if (p.group.visible) p.tick(k);
    this.u.uRing.value = this.wave >= 1 ? 99 : Math.max(0, this.wave - 0.12) ** 1.7 * 17;
    (this.dust.material as ShaderMaterial).uniforms.uPuff.value += k;

    const a = (v.turn * Math.PI) / 180, r = (v.rise * Math.PI) / 180, size = this.box;
    this.camera.position.set(v.x + Math.sin(a) * Math.cos(r) * v.far, v.look + Math.sin(r) * v.far, v.z + Math.cos(a) * Math.cos(r) * v.far);
    this.camera.lookAt(v.x, v.look, v.z);
    this.jolt *= Math.exp(-9 * k); this.camera.position.y += this.jolt * Math.sin(this.clock * 62); this.camera.updateMatrixWorld();
    this.pulled = spring(this.pulled, this.hung ? 0 : 1, 4, k); this.board.visible = this.lit && this.room === 'hall' && this.pulled < 0.9;
    this.board.position.set(-Math.sin(a) * BACK, HANG + this.pulled * 2.5, -Math.cos(a) * BACK); this.board.rotation.y = a;
    this.camera.near = closest(v.far); this.camera.setViewOffset(size.x, size.y, -v.aside * size.x, v.up * size.y, size.x, size.y);
    const next = this.sharp || this.page ? null : this.pace.beat(this.worked ? 0 : took, quick); this.worked = false; if (this.pace.proven !== this.told) this.learn(); if (next !== null && Math.abs(next - this.ratio) > 0.01) { if (next > this.ratio) this.most = this.top; this.ratio = next; this.fit(); void this.refit(); }
    this.renderer.render(this.scene, this.camera);
  }
  /** Remembers what this device can do. As sharp as this window gets is no limit, a bigger one may have shown more. */
  private learn() { const at = (this.told = this.pace.proven), n = at * at * this.box.x * this.box.y; this.known = at < this.top ? n : Math.max(n, this.known ?? 0); remembered.set(this.known); }
  /** Whether pictures are as small as on a phone. A video to share never is. */
  get tiny() { return this.quality === 'low' && Math.min(this.box.x, this.box.y) <= 500; }
  /** How many pixels each picture has. */
  get pixels() { return this.part.wide * this.part.tall; }
}

/** The three lights hang this far behind the middle of the platform, and this high. */
const BACK = 4.7, HANG = 2.5;
/** Where you see them, in metres from the athlete's feet, as if they were right over them. */
export function lightsAt({ far, rise, look }: Pick<View, 'far' | 'rise' | 'look'>) {
  const r = (rise * Math.PI) / 180, k = far / (far + BACK * Math.cos(r) - (HANG - look) * Math.sin(r)), y = look + ((HANG - look) * Math.cos(r) + BACK * Math.sin(r)) * k;
  return { l: -0.75 * k, t: y + 0.2 * k, r: 0.75 * k, b: y - 0.2 * k };
}

/** Nothing nearer to the camera than this gets drawn. Whatever stands more than 7 metres in front of the athlete would only be in the way. */
export const closest = (far: number) => Math.max(0.1, far - 7);

type Size = { x: number; y: number };
/** What a picture gets of the canvas, in pixels. */
export interface Part { /** Pixels for each point on the page. */ ratio: number; wide: number; tall: number; /** How big the whole canvas is on the page then. */ w: number; h: number; /** The canvas has fewer pixels than the picture should get. */ short: boolean }
/** A picture with fewer pixels than the canvas is drawn in the canvas's bottom left corner and stretched to its place. The canvas keeps its size, because
 *  a change makes the page wait for the graphics card, and for everybody who's using it. While the body tracker was reading from it, that took up to 1.6 seconds. */
export function part(box: Size, want: number, has: Size): Part {
  const right = canvasFor(box, want), fits = right.x <= has.x && right.y <= has.y, ratio = fits ? want : Math.min(want, has.x / box.x, has.y / box.y), { x: wide, y: tall } = fits ? right : canvasFor(box, ratio);
  const over = (all: number, some: number) => all / (some < all ? some - 0.5 : some); // half a pixel stays out of sight, or the unused one beside it would shine through
  return { ratio, wide, tall, w: box.x * over(has.x, wide), h: box.y * over(has.y, tall), short: want - ratio > 0.01 };
}

/** A canvas that's just right for `box`, with that many pixels for each point on the page. */
export const canvasFor = (box: Size, ratio: number): Size => ({ x: Math.round(box.x * ratio), y: Math.round(box.y * ratio) });

/** How many pixels a picture starts with, and the most it can grow to. */
const FIRST = 2.0e6, MOST = 4.2e6, LEAST = 0.6;
/** Pixels for each point on the page: what the first picture has, and the most there can be. A phone's screen is so fine that it starts with fewer. */
export function startWith({ x, y }: Size, dense: number, low: boolean) { const top = Math.min(dense, 2, Math.sqrt(MOST / (x * y))); return { top, first: Math.min(top, Math.sqrt(FIRST / (x * y)), low ? 1.5 : 2) }; }
/** How many pixels this device drew smoothly the last time. */
const remembered = { get: () => { try { return Number(localStorage.getItem('fitform.pixels')) || null; } catch { return null; } }, set: (n: number) => { try { localStorage.setItem('fitform.pixels', String(Math.round(n))); } catch { /* private window */ } } };

/** Whether it's time for the next picture, `since` milliseconds after the last one. 60 a second are plenty, even on a fast screen. Only while the page moves under your hand, and so is `quick`, every picture the screen can show is worth it, up to about 190.
 *  On a phone he stands still while your `finger` scrolls past him, so there 30 will do, and the graphics card has time for the page. */
export const due = (since: number, quick: boolean, finger = false) => since >= (quick ? 5.2 : finger ? 27 : 10.5);

/** Keeps the picture smooth: fewer pixels when frames come late, more when there's time to spare. */
export class Pace {
  /** Whether it can draw every picture of a fast screen while the page moves. */
  quick = true;
  /** The size to draw at now, and the most it can be while the page moves. That's no limit until the first time it's too much. */
  private now = 0; private swift = Infinity; private first = 1; private run: number[] = []; private ran = 0; private running = false;
  private at = 0; private top = 1; private clock = 0; private n = 0; private late = 0; private skip = true;
  /** The size at which everything was on time for five seconds in a row, or the best a slow device can do. The next visit starts with it. */
  proven = 0;
  private good = 0; private held = 0; private stuck = 0; private wait = 30; private drops: { from: number; share: number; each: number }[] = []; private long = false;
  /** Sets the range for a new size. What it learned about this device still holds, and so does what's `known` from another visit. */
  fit(first: number, top: number, known?: number | null): number { this.top = top; this.first = first; this.at = Math.min(this.at || (known && Math.max(LEAST, known)) || first, top); if (this.swift < Infinity) this.swift = first; return (this.now = this.at); }
  /** Takes the time since the last picture, or 0 if that says nothing, and whether they come one right after the other because the page moves. Gives the size to draw at when it changes, or null. */
  beat(dt: number, quick = false): number | null {
    this.judge(dt); if (quick && this.running && dt > 0) this.hurry(dt); this.running = quick;
    const was = this.now; this.now = quick ? Math.min(this.at, this.swift) : this.at; return this.now === was ? null : this.now;
  }
  /** Looks at a second of pictures that came one right after the other. If too many had to wait, there'll be fewer pixels while the page moves. If that's not enough, it goes back to 60 a second. */
  private hurry(dt: number) {
    this.run.push(dt); this.ran += dt; if (this.ran < 1) return;
    const all = this.run.sort((a, b) => a - b), usual = all[all.length >> 2], late = all.filter(x => x > usual * 1.5).length / all.length; this.run = []; this.ran = 0;
    if (usual > 1 / 80 || late <= 0.1) return; // on an ordinary screen there's nothing to win
    if (Math.min(this.at, this.swift) > this.first) this.swift = this.first; else this.quick = false;
  }
  private judge(dt: number) {
    const long = dt > 0.25, hidden = long && !this.long; this.long = long; if (dt <= 0 || hidden) return; // one long wait is a tab that was hidden. More of them are a slow device
    this.clock += dt; this.n++; if (dt > 1 / 45) this.late++;
    if (this.clock < 1) return;
    const share = this.late / this.n, each = this.clock / this.n, was = this.at; this.clock = this.n = this.late = 0; this.held = Math.max(0, this.held - 1); this.stuck = Math.max(0, this.stuck - 1);
    if (this.skip) { this.skip = false; return; } // the second after a change isn't typical
    if (share > 0.2) {
      this.good = 0;
      const first = this.drops[0];
      // As few pixels as it goes, and still no better: something else is slow, or the browser holds back. A blurry picture won't help.
      if (first && this.at <= LEAST) { if (share < first.share * 0.8 || each < first.each * 0.9) { this.proven = this.at; return; } this.at = first.from; this.drops = []; this.stuck = this.held = this.wait; this.wait *= 20; this.skip = true; return; }
      if (this.stuck) return;
      this.drops.push({ from: this.at, share, each }); this.at = Math.max(LEAST, this.at * 0.8);
    } else if (share < 0.03) {
      this.drops = [];
      if (++this.good >= 5) this.proven = this.at;
      if (this.good >= 5 && !this.held && this.at < this.top) { this.at = Math.min(this.top, this.at * 1.12); this.good = 0; }
    } else { this.good = 0; this.drops = []; }
    if (this.at === was) return;
    if (this.at < was) this.held = 30; // don't try more again for a while
    this.skip = true;
  }
}
