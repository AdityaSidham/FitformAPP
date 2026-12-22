// One room that is really two: a weight hall with a competition platform, and a daylight studio.
// Changing room sends a ring of the new one outward from the athlete's feet while the lights go down and come back up.
import {
  type Object3D,
  AdditiveBlending, BackSide, BufferAttribute, BufferGeometry, CanvasTexture, Color, CylinderGeometry, DirectionalLight, Group, HemisphereLight, LatheGeometry, LinearFilter, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  NeutralToneMapping, PCFShadowMap, PerspectiveCamera, PMREMGenerator, PlaneGeometry, Points, Scene, ShaderMaterial, SphereGeometry, SpotLight, SRGBColorSpace, TextureLoader, Vector2, Vector3, Vector4, WebGLRenderer, type Texture,
} from 'three';

export type Room = 'hall' | 'studio';
/** Where to look from. Angles in degrees: `turn` 0 is the athlete's front and 90 their left side. `aside` slides the picture right, as a share of the screen. */
export interface View { turn: number; rise: number; far: number; look: number; aside: number; up: number }
export type Quality = 'high' | 'low';

const BLOBS = 10, WAVE = 0.95;
const LIGHT = {
  hall: { key: 175, keyAt: new Vector3(-1.9, 5.7, 3.9), keyColour: '#fff4e4', rim: 1.7, rimColour: '#d5e2f2', sky: 0.5, env: 0.5, exposure: 1.0 },
  studio: { key: 205, keyAt: new Vector3(-4.8, 4.9, 3.6), keyColour: '#fff8ec', rim: 0.45, rimColour: '#ffffff', sky: 1.25, env: 0.62, exposure: 0.98 },
};
const spring = (now: number, to: number, speed: number, dt: number) => to + (now - to) * Math.exp(-speed * dt);

function canvas(size: number, draw: (x: CanvasRenderingContext2D, s: number) => void): CanvasTexture {
  const c = Object.assign(document.createElement('canvas'), { width: size, height: size });
  draw(c.getContext('2d')!, size);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.minFilter = LinearFilter; t.generateMipmaps = false;
  return t;
}
/** What the main light shines through: a soft round lamp in the hall, tall windows in the studio. */
const GOBO = {
  hall: () => canvas(256, (x, s) => { const g = x.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2); g.addColorStop(0, '#fff'); g.addColorStop(0.42, '#eee'); g.addColorStop(0.75, '#555'); g.addColorStop(1, '#000'); x.fillStyle = g; x.fillRect(0, 0, s, s); }),
  studio: () => canvas(512, (x, s) => {
    x.fillStyle = '#5e5e5e'; x.fillRect(0, 0, s, s); x.filter = `blur(${s / 110}px)`; x.fillStyle = '#fff';
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) x.fillRect(s * (0.05 + i * 0.235), s * (0.05 + j * 0.23), s * 0.2, s * 0.205);
  }),
};

export class Stage {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(27, 1, 0.1, 60);
  readonly renderer: WebGLRenderer;
  /** Everything that stands on the floor. */
  readonly floor = new Group();
  room: Room = 'hall';
  private view: View = { turn: 24, rise: 7, far: 5.6, look: 0.98, aside: 0, up: 0 };
  private goal: View = { ...this.view };
  private wave = 1; private from: Room = 'hall'; private swapped = true; private clock = 0;
  private u = { uNew: { value: 0 }, uOld: { value: 0 }, uRing: { value: 99 }, uBlobs: { value: Array.from({ length: BLOBS }, () => new Vector4(0, -9, 0, 0)) }, uWood: { value: null as Texture | null }, uTime: { value: 0 } };
  private key = new SpotLight('#fff', 1, 0, 0.42, 0.6, 1.6);
  private rims = [new DirectionalLight(), new DirectionalLight()];
  private sky = new HemisphereLight('#f3f8ff', '#8d8a84', 1);
  private gobo = { hall: GOBO.hall(), studio: GOBO.studio() };
  private env: Record<Room, Texture>;
  private dust: Points; private lamps: Mesh[] = []; private lit = false; private board = new Group(); private glow: Mesh;
  /** Pixels drawn for each point on the page. It moves up and down to keep the picture smooth. */
  private ratio = 1; private pace = new Pace();

  constructor(canvasEl: HTMLCanvasElement, readonly quality: Quality = 'high', private sharp = false) {
    this.renderer = new WebGLRenderer({ canvas: canvasEl, antialias: true, powerPreference: 'high-performance' });
    this.renderer.toneMapping = NeutralToneMapping;
    this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = PCFShadowMap;
    this.env = this.reflections(); this.scene.background = new Color();
    this.u.uWood.value = new TextureLoader().load(`${import.meta.env.BASE_URL}room/wood.webp`, t => { t.colorSpace = SRGBColorSpace; t.anisotropy = this.renderer.capabilities.getMaxAnisotropy(); t.needsUpdate = true; });

    this.key.castShadow = true; this.key.shadow.mapSize.setScalar(quality === 'high' ? 2048 : 1024); this.key.shadow.radius = 5; this.key.shadow.bias = -0.0004; this.key.shadow.normalBias = 0.03;
    this.key.shadow.camera.near = 2; this.key.shadow.camera.far = 14; this.key.target.position.set(0, 0.85, 0);
    this.rims[0].position.set(3.4, 3.2, -4.2); this.rims[1].position.set(-3.8, 2.6, -3.6);
    this.scene.add(this.key, this.key.target, ...this.rims, this.sky, this.floor, this.shell());
    this.scene.add((this.glow = this.beam()), (this.dust = this.motes()));
    this.referees();
    this.settle();
  }

  /** What shiny things reflect: strips of light in the hall, big windows in the studio. */
  private reflections(): Record<Room, Texture> {
    const pmrem = new PMREMGenerator(this.renderer), make = (room: Room) => {
      const s = new Scene(), hall = room === 'hall', panel = (w: number, h: number, x: number, y: number, z: number, k: number) => { const m = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ color: new Color(k, k, k), side: 2 })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m); };
      s.add(new Mesh(new SphereGeometry(9, 24, 16), new MeshBasicMaterial({ color: hall ? '#1a2024' : '#a9b0b0', side: BackSide })));
      if (hall) { panel(1.1, 7, -3.5, 5, 1, 9); panel(1.1, 7, 3.5, 5, 1, 7); panel(6, 0.5, 0, 2, -7, 3); } else { panel(5, 5, -6, 3, 3, 4); panel(3, 5, 6, 2, 0, 1.4); panel(9, 4, 0, 7, 0, 1.6); }
      return pmrem.fromScene(s, 0.03).texture;
    };
    const out = { hall: make('hall'), studio: make('studio') };
    pmrem.dispose();
    return out;
  }

  /** Floor and wall in one curved sheet, painted as whichever room it is. */
  private shell(): Mesh {
    // Many small steps, so no triangle on screen also reaches behind the camera, which can leave hairline gaps.
    const profile: Vector2[] = Array.from({ length: 25 }, (_, i) => new Vector2(Math.max(0.001, (i / 24) * 6.2), 0));
    for (let i = 1; i <= 14; i++) { const a = (i / 14) * (Math.PI / 2); profile.push(new Vector2(6.2 + 2.6 * Math.sin(a), 2.6 * (1 - Math.cos(a)))); }
    profile.push(new Vector2(8.8, 9));
    const m = new MeshStandardMaterial({ color: '#fff', roughness: 0.9, side: BackSide });
    m.onBeforeCompile = s => {
      Object.assign(s.uniforms, this.u);
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vAt;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvAt = position;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', /* glsl */`#include <common>
        varying vec3 vAt; uniform float uNew, uOld, uRing, uTime; uniform vec4 uBlobs[${BLOBS}]; uniform sampler2D uWood; float gloss = .9;
        float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); }
        float h2(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
        float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
        vec3 paint(float hall, vec3 p, out float shine) {
          float r = length(p.xz), wall = smoothstep(.0, 1.6, p.y);
          if (hall < .5) { shine = .8; return mix(vec3(.60, .625, .62), vec3(.66, .69, .69), wall) * (.985 + .03 * n2(p.xz * 3.)); }
          float far = fwidth(p.x) + fwidth(p.z), fine = clamp(1. - far * 90., 0., 1.);
          vec3 rubber = vec3(.030, .036, .041) * (.85 + .3 * n2(p.xz * 14.)) + fine * step(.86, h2(floor(p.xz * 260.))) * .05;
          vec2 seam = abs(fract(p.xz + .5 * vec2(1., 1.)) - .5); rubber *= .72 + .28 * smoothstep(.0, .006 + far, .5 - max(seam.x, seam.y));
          float a = atan(p.x, p.z), rib = abs(fract(a * 17.) - .5);
          vec3 side = vec3(.052, .062, .069) * (.62 + .38 * smoothstep(.02, .06, rib));
          vec2 q = vec2(p.x / 3.2, (p.z - .15) / 2.6); float in1 = max(abs(q.x) * 3.2 - 1.6, abs(q.y) * 2.6 - 1.3), e = max(far, .002);
          vec3 wood = texture2D(uWood, vec2(q.x + .5, .5 - q.y)).rgb; wood = wood * mix(vec3(.80), vec3(1.), .5);
          float line = ss(e, -e, abs(in1 + .085) - .022);
          vec3 c = mix(rubber, mix(wood, vec3(.80, .82, .81), line * .92), ss(e, -e, in1));
          c *= 1. - .75 * ss(.03, .0, in1) * smoothstep(-e, e, in1);
          shine = mix(.88, .5 + .18 * wood.r, ss(e, -e, in1));
          return mix(c, side, wall);
        }`)
        .replace('#include <color_fragment>', /* glsl */`
          float edge = length(vAt.xz) + vAt.y * .8 + .25 * n2(vec2(atan(vAt.x, vAt.z) * 3., uTime * 2.)), s1, s2;
          float k = ss(uRing + .03, uRing - .03, edge); vec3 fresh = paint(uNew, vAt, s1), old = fresh; s2 = s1; if (k < 1.) old = paint(uOld, vAt, s2); // both rooms only while the ring travels
          diffuseColor.rgb = mix(old, fresh, k); gloss = mix(s2, s1, k);
          float chalk = exp(-25. * (edge - uRing) * (edge - uRing)) * step(uRing, 20.);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.93), chalk * .85);
          float open = 1.;
          for (int i = 0; i < ${BLOBS}; i++) { vec3 d = uBlobs[i].xyz - vAt; float r2 = uBlobs[i].w * uBlobs[i].w; open *= 1. - .82 * r2 / (dot(d, d) + r2) * step(1e-5, r2); }`)
        .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gloss;')
        .replace('#include <emissivemap_fragment>', /* glsl */`
          float lit = mix(uOld, uNew, k); totalEmissiveRadiance += lit * vec3(.030, .037, .042) * smoothstep(.2, 2.2, vAt.y) * ss(7.5, 1.5, vAt.y);`)
        .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= open; reflectedLight.indirectSpecular *= open; reflectedLight.directDiffuse *= mix(1., open, .55); reflectedLight.directSpecular *= open;');
    };
    const shell = new Mesh(new LatheGeometry(profile, 128), m);
    shell.receiveShadow = true;
    return shell;
  }

  /** The haze under the hall's lamp. */
  private beam(): Mesh {
    const m = new ShaderMaterial({
      transparent: true, depthWrite: false, blending: AdditiveBlending, side: 2, uniforms: { uK: { value: 1 } },
      vertexShader: 'varying vec3 vN, vE; varying float vH; void main() { vH = position.y; vec4 p = modelViewMatrix * vec4(position, 1.); vN = normalMatrix * normal; vE = -p.xyz; gl_Position = projectionMatrix * p; }',
      fragmentShader: 'uniform float uK; varying vec3 vN, vE; varying float vH; void main() { float f = abs(dot(normalize(vN), normalize(vE))); gl_FragColor = vec4(vec3(1., .95, .86) * pow(f, 2.4) * smoothstep(-3.1, 2.6, vH) * .085 * uK, 1.); }',
    });
    const cone = new Mesh(new CylinderGeometry(0.25, 2.3, 6.4, 48, 1, true), m);
    cone.position.set(-0.75, 3.15, 1.1); cone.rotation.set(-0.36, 0, -0.23); cone.renderOrder = 5;
    return cone;
  }

  /** Chalk hanging in the air, and the puff when a bar lands. */
  private motes(): Points {
    const n = this.quality === 'high' ? 420 : 160, at = new Float32Array(n * 3), kind = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { at.set([(Math.random() - 0.5) * 5, Math.random() * 3.2, (Math.random() - 0.5) * 4], i * 3); kind.set([Math.random(), Math.random(), i < n * 0.4 ? 0 : 1], i * 3); }
    const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(at, 3)); g.setAttribute('kind', new BufferAttribute(kind, 3));
    const m = new ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { uTime: this.u.uTime, uPuff: { value: 99 }, uAt: { value: new Vector3() }, uWide: { value: 0.9 }, uSize: { value: 1 }, uInk: { value: 1 } },
      vertexShader: /* glsl */`float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); }
        attribute vec3 kind; uniform float uTime, uPuff, uWide, uSize; uniform vec3 uAt; varying float vA;
        void main() { vec3 p = position; float s = .0045;
          if (kind.z < .5) { p.y = mod(p.y + uTime * (.02 + kind.x * .03), 3.2); p.x += sin(uTime * .3 + kind.y * 40.) * .12; vA = .5 * kind.y * smoothstep(0., .4, p.y) * ss(3.2, 2.4, p.y); }
          else { float a = kind.y * 6.283, side = kind.x < .5 ? -1. : 1., k = 1. - exp(-uPuff * 3.2); vec3 go = vec3(cos(a) * .55, abs(sin(kind.x * 91.)) * .55, sin(a) * .55) * (.35 + kind.x);
            p = uAt + vec3(side * uWide, .02, 0.) + go * k + vec3(0., -.05 * uPuff * uPuff, 0.); s = .012 + .03 * k; vA = .34 * ss(1.7, 0., uPuff) * step(uPuff, 2.); }
          vec4 v = modelViewMatrix * vec4(p, 1.); gl_Position = projectionMatrix * v; gl_PointSize = s * uSize / -v.z; }`,
      fragmentShader: 'float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); } uniform float uInk; varying float vA; void main() { float d = length(gl_PointCoord - .5) * 2.; float a = vA * ss(1., .1, d); if (a < .004) discard; gl_FragColor = vec4(vec3(.95) , a * uInk); }',
    });
    const p = new Points(g, m); p.frustumCulled = false; p.renderOrder = 6;
    return p;
  }

  /** The three referee lamps on the back wall. */
  private referees() {
    const box = new Mesh(new CylinderGeometry(0.2, 0.2, 1.5, 32, 1), new MeshStandardMaterial({ color: '#161b1e', roughness: 0.6 }));
    box.rotation.z = Math.PI / 2; box.scale.set(1, 1, 0.4); this.board.add(box);
    for (const x of [-0.46, 0, 0.46]) {
      const lamp = new Mesh(new CylinderGeometry(0.14, 0.14, 0.02, 48), new MeshStandardMaterial({ color: '#2b3338', roughness: 0.35, emissive: '#000' }));
      lamp.rotation.x = Math.PI / 2; lamp.position.set(x, 0, 0.085); this.board.add(lamp); this.lamps.push(lamp);
    }
    this.board.scale.setScalar(1.0); this.scene.add(this.board);
  }
  /** Lights the lamps: true is white, false is red, null is off. */
  judge(calls: (boolean | null)[] | null) {
    this.lit = !!calls; this.board.visible = this.lit && this.room === 'hall';
    if (!calls) return;
    this.lamps.forEach((l, i) => { const c = calls[i] ?? null, m = l.material as MeshStandardMaterial; m.emissive.set(c === null ? '#000' : c ? '#ffffff' : '#e00914'); m.emissiveIntensity = c === null ? 0 : c ? 1.5 : 1; m.color.set(c === null ? '#2b3338' : '#000'); });
  }

  /** Changes room. `quick` skips the ring. */
  enter(room: Room, quick = false) {
    if (room === this.room && this.wave >= 1) return;
    this.from = this.room; this.room = room; this.wave = quick ? 1 : 0; this.swapped = false;
    if (quick) this.settle();
  }
  puff(at = new Vector3(), wide = 0.85) { const u = (this.dust.material as ShaderMaterial).uniforms; u.uPuff.value = 0; u.uAt.value.copy(at); u.uWide.value = wide; }

  /** The size of the picture on the page. */
  get size() { return this.renderer.getSize(new Vector2()); }
  private jolt = 0;
  /** A knock, in metres. It dies away by itself. */
  shake(by: number) { this.jolt = by; }
  /** Where the view is now, in degrees around the body. */
  get heading() { return this.view.turn; }
  /** Moves the view. It glides there unless `quick`. */
  see(view: Partial<View>, quick = false) { Object.assign(this.goal, view); if (quick) Object.assign(this.view, this.goal); }
  /** Dark spots where the body and the weight touch the floor. */
  ground(spots: [Vector3, number][]) { this.u.uBlobs.value.forEach((b, i) => { const s = spots[i]; if (s) b.set(s[0].x, s[0].y, s[0].z, s[1]); else b.set(0, -9, 0, 0); }); }

  private settle() { this.wave = 1; this.light(this.room, 1); }
  private light(room: Room, k: number) {
    const l = LIGHT[room];
    if (!this.swapped || this.scene.environment !== this.env[room]) { this.scene.environment = this.env[room]; this.key.map = this.gobo[room]; this.key.position.copy(l.keyAt); this.key.color.set(l.keyColour); this.rims.forEach(r => r.color.set(l.rimColour)); this.swapped = true; }
    this.key.intensity = l.key * k; this.rims[0].intensity = l.rim * k; this.rims[1].intensity = l.rim * 0.7 * k; this.sky.intensity = l.sky * (0.25 + 0.75 * k);
    this.scene.environmentIntensity = l.env * (0.3 + 0.7 * k); this.renderer.toneMappingExposure = l.exposure;
    (this.scene.background as Color).set(room === 'hall' ? '#4a4038' : '#dfe3e2').multiplyScalar(0.3 + 0.7 * k);
    const hall = room === 'hall' ? k : 0;
    (this.glow.material as ShaderMaterial).uniforms.uK.value = hall; this.glow.visible = hall > 0.01;
    this.board.visible = room === 'hall' && this.lit;
    (this.dust.material as ShaderMaterial).uniforms.uInk.value = room === 'hall' ? 1 : 1.6;
  }

  resize(w: number, h: number) {
    const top = Math.min(devicePixelRatio, 2, Math.sqrt(MOST / (w * h)));
    this.ratio = this.sharp ? devicePixelRatio : this.pace.fit(Math.min(top, Math.sqrt(FIRST / (w * h))), top);
    this.renderer.setPixelRatio(this.ratio); this.renderer.setSize(w, h, false); this.camera.aspect = w / h;
    (this.dust.material as ShaderMaterial).uniforms.uSize.value = (h * this.ratio) / Math.tan((this.camera.fov * Math.PI) / 360) / 2;
  }

  /** Gets everything ready to draw while the page stays responsive. */
  async warm() { const hidden: Object3D[] = []; this.scene.traverse(o => { if (!o.visible) { hidden.push(o); o.visible = true; } }); const ready = this.renderer.compileAsync(this.scene, this.camera); hidden.forEach(o => { o.visible = false; }); await ready; }

  /** Draws one frame. */
  draw(dt: number) {
    const v = this.view, g = this.goal, k = Math.min(dt, 0.1);
    this.clock += dt; this.u.uTime.value = this.clock;
    let turn = (g.turn - v.turn) % 360; if (turn > 180) turn -= 360; if (turn < -180) turn += 360;
    v.turn += turn * (1 - Math.exp(-3.4 * k));
    for (const key of ['rise', 'far', 'look', 'aside', 'up'] as const) v[key] = spring(v[key], g[key], 3.4, k);

    if (this.wave < 1) {
      this.wave = Math.min(1, this.wave + k / WAVE);
      const w = this.wave, dark = w < 0.3 ? 1 - w / 0.3 : Math.min(1, (w - 0.38) / 0.4);
      this.light(w < 0.34 ? this.from : this.room, Math.max(0.05, dark));
    }
    this.u.uNew.value = this.room === 'hall' ? 1 : 0; this.u.uOld.value = this.from === 'hall' ? 1 : 0;
    this.u.uRing.value = this.wave >= 1 ? 99 : Math.max(0, this.wave - 0.12) ** 1.7 * 17;
    (this.dust.material as ShaderMaterial).uniforms.uPuff.value += k;

    const a = (v.turn * Math.PI) / 180, r = (v.rise * Math.PI) / 180, size = this.renderer.getSize(new Vector2());
    this.camera.position.set(Math.sin(a) * Math.cos(r) * v.far, v.look + Math.sin(r) * v.far, Math.cos(a) * Math.cos(r) * v.far);
    this.camera.lookAt(0, v.look, 0);
    this.jolt *= Math.exp(-9 * k); this.camera.position.y += this.jolt * Math.sin(this.clock * 62); this.camera.updateMatrixWorld();
    this.board.position.set(-Math.sin(a) * 4.7, 2.5, -Math.cos(a) * 4.7); this.board.rotation.y = a;
    this.camera.setViewOffset(size.x, size.y, -v.aside * size.x, v.up * size.y, size.x, size.y);
    this.renderer.render(this.scene, this.camera);
    const next = this.sharp ? null : this.pace.beat(dt);
    if (next !== null && Math.abs(next - this.ratio) > 0.01) { const s = this.renderer.getSize(new Vector2()); this.resize(s.x, s.y); }
  }
  /** How many pixels each picture has. */
  get pixels() { const c = this.renderer.domElement; return c.width * c.height; }
}

/** How many pixels a picture starts with, and the most it can grow to. */
const FIRST = 2.0e6, MOST = 4.2e6, LEAST = 0.6;

/** Keeps the picture smooth: fewer pixels when frames come late, more when there's time to spare. */
export class Pace {
  private at = 0; private top = 1; private clock = 0; private n = 0; private late = 0; private skip = true;
  private good = 0; private held = 0; private stuck = 0; private wait = 30; private drops: { from: number; share: number }[] = [];
  /** Sets the range for a new size. What it learned about this device still holds. */
  fit(first: number, top: number): number { this.top = top; this.at = this.at ? Math.min(this.at, top) : first; return this.at; }
  /** Takes the time since the last picture. Gives the new size once a second, or null. */
  beat(dt: number): number | null {
    if (dt > 0.25 || dt <= 0) return null; // the tab was hidden
    this.clock += dt; this.n++; if (dt > 1 / 45) this.late++;
    if (this.clock < 1) return null;
    const share = this.late / this.n, was = this.at; this.clock = this.n = this.late = 0; this.held = Math.max(0, this.held - 1); this.stuck = Math.max(0, this.stuck - 1);
    if (this.skip) { this.skip = false; return null; } // the second after a change isn't typical
    if (share > 0.2) {
      this.good = 0;
      const first = this.drops[0];
      // As few pixels as it goes, and still no better: something else is slow, or the browser holds back. A blurry picture won't help.
      if (first && this.at <= LEAST) { if (share < first.share * 0.8) return null; this.at = first.from; this.drops = []; this.stuck = this.held = this.wait; this.wait *= 20; this.skip = true; return this.at; }
      if (this.stuck) return null;
      this.drops.push({ from: this.at, share }); this.at = Math.max(LEAST, this.at * 0.8);
    } else if (share < 0.03) {
      this.drops = [];
      if (++this.good >= 5 && !this.held && this.at < this.top) { this.at = Math.min(this.top, this.at * 1.12); this.good = 0; }
    } else { this.good = 0; this.drops = []; }
    if (this.at === was) return null;
    if (this.at < was) this.held = 30; // don't try more again for a while
    this.skip = true; return this.at;
  }
}
