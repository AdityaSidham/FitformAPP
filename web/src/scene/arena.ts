// The room for training with weights: a round arena, dark except for the platform, with people in the stands.
import {
  AdditiveBlending, BackSide, BufferAttribute, BufferGeometry, CanvasTexture, Color, CylinderGeometry, DataTexture, DoubleSide, Group, InstancedBufferAttribute, InstancedBufferGeometry, LatheGeometry, Mesh, MeshStandardMaterial,
  Points, Quaternion, RepeatWrapping, RingGeometry, ShaderChunk, ShaderMaterial, Sphere, SRGBColorSpace, Vector2, Vector3, type IUniform, type Texture,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { folder } from '../folder';
import { AISLES, RINGS, seats, type Seat } from './seats';
import { type Own, type Place, type Shared, RING, SCALE, TOUCH, picture, ringed } from './rooms';

const EDGE = 8.3, SIGN = [0.36, 0.8] as const, WALL = 17.8; // where the stands begin, how high the sign hangs, and the back wall
export type Tone = 'calm' | 'good' | 'bad';
const TONES: Record<Tone, [Color, number]> = { calm: [new Color('#c4cdd0'), 0.5], good: [new Color('#ffffff'), 1.5], bad: [new Color('#ff2a38'), 1.1] };

/** What lights the stands: the bright platform, a few cold lamps high up, and haze in between. */
const SEEN = /* glsl */`
  vec3 stands(vec3 p, vec3 n, vec3 paint) {
    vec3 to = vec3(0., 1.4, 0.) - p; float d = dot(to, to); to /= sqrt(d);
    vec3 l = vec3(1., .89, .74) * max(dot(n, to), 0.) * 15. / d + vec3(.58, .74, .95) * pow(max(dot(n, normalize(vec3(p.x, 13., p.z))), 0.), 2.) * .085 + vec3(.012, .015, .018);
    return paint * l;
  }
  vec3 hazy(vec3 c, float far) { return mix(vec3(.026, .032, .037), c, exp(-far * .024)); }`;
const FINISH = '\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n';

export class Arena implements Place {
  readonly group = new Group();
  readonly ready: Promise<void>;
  private own: Own = { uSide: { value: 1 }, uLit: { value: 1 } };
  private crowd = { uCheer: { value: 0 }, uUp: { value: 0 } }; private beams: ShaderMaterial[] = [];
  private led: { uText: IUniform<Texture>; uTone: IUniform<Color>; uPower: IUniform<number>; uSlide: IUniform<number>; uQuiet: IUniform<number> };
  private goal = TONES.calm; private back = 0; private words = ''; private wood: IUniform<Texture> = { value: Object.assign(new DataTexture(new Uint8Array([188, 134, 80, 255]), 1, 1), { colorSpace: SRGBColorSpace, needsUpdate: true }) };

  constructor(private shared: Shared, private sharp: number, private many: { rows: number; share: number }, public calm: boolean) {
    this.led = { uText: { value: this.letters('FitForm') }, uTone: { value: TONES.calm[0].clone() }, uPower: { value: TONES.calm[1] }, uSlide: { value: 0 }, uQuiet: { value: 0 } };
    this.group.visible = false; this.group.add(this.floor(), this.bowl(), this.sign(), ...this.lamps());
    this.ready = this.load().catch(e => { console.warn('arena:', e); }); // it works without people too
    void document.fonts?.ready.then(() => this.write(this.words || 'FitForm', true));
  }

  private async load() {
    const at = `${folder('room')}/`;
    await Promise.all([
      picture(`${at}wood.webp`, true, this.sharp).then(t => { this.wood.value = t; }),
      new GLTFLoader().loadAsync(`${at}crowd.glb`).then(g => { this.group.add(...this.people(g.scene.children as Mesh[])); }),
    ]);
  }

  /** The dark, shiny floor with the wooden platform in it. */
  private floor() {
    const m = new MeshStandardMaterial({ color: '#fff' }); m.name = 'arena floor';
    ringed(m, this.shared, this.own, s => {
      Object.assign(s.uniforms, { uBlobs: this.shared.uBlobs, uWood: this.wood, uTone: this.led.uTone, uPower: this.led.uPower });
      s.fragmentShader = s.fragmentShader.replace('varying vec3 vAt;', `varying vec3 vAt; uniform sampler2D uWood; uniform vec3 uTone; uniform float uPower; ${TOUCH} `).replace('#include <clipping_planes_pars_fragment>', `#include <clipping_planes_pars_fragment>\n${SCALE}`)
        .replace('#include <color_fragment>', /* glsl */`
          vec3 p = vAt; float far = fwidth(p.x) + fwidth(p.z), e = max(far, .002);
          vec3 rubber = vec3(.020, .024, .028) * (.85 + .3 * n2(p.xz * 14.));
          vec2 q = vec2(p.x / 3.2, (p.z - .15) / 2.6); float in1 = max(abs(q.x) * 3.2 - 1.6, abs(q.y) * 2.6 - 1.3);
          vec3 wood = texture2D(uWood, vec2(q.x + .5, .5 + q.y)).rgb * .9;
          float line = ss(e, -e, abs(in1 + .085) - .022), on = ss(e, -e, in1);
          float mark = scale(p.xz, 2.75, .012) * (1. - on);
          vec3 c = mix(mix(rubber, vec3(.42, .46, .48), mark * .55), mix(wood, vec3(.80, .82, .81), line * .92), on);
          c *= 1. - .75 * ss(.03, .0, in1) * smoothstep(-e, e, in1);
          diffuseColor.rgb = mix(c, vec3(.93), chalk); float open = touch(vAt);`)
        .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = mix(.42 + .14 * n2(p.xz * 3.) + .2 * mark, .5 + .18 * wood.r, on);')
        // Only the lamp over the platform lights this floor. What shapes the athlete would turn it grey.
        .replace('#include <lights_fragment_begin>', ShaderChunk.lights_fragment_begin.replaceAll('NUM_DIR_LIGHTS', '0').replaceAll('NUM_HEMI_LIGHTS', '0').replace('getAmbientLightIrradiance( ambientLightColor )', 'vec3( .5, .54, .58 ) * uLit')).replace('#include <lights_fragment_maps>', '')
        .replace('#include <emissivemap_fragment>', /* glsl */`
          { // The sign round the stands shows in the floor, blurred the further its light has come.
            vec3 r = reflect(normalize(vAt - cameraPosition), vec3(0., 1., 0.)); float a = dot(r.xz, r.xz), b = dot(vAt.xz, r.xz), k = dot(vAt.xz, vAt.xz) - ${(EDGE * EDGE).toFixed(2)};
            float t = (-b + sqrt(max(b * b - a * k, 0.))) / a, y = t * r.y, soft = .03 + t * .045, f = .04 + .96 * pow(1. - r.y, 5.);
            totalEmissiveRadiance += uLit * (1. - on) * f * (uTone * uPower * .17 * ss(${SIGN[0]} - soft, ${SIGN[0]} + soft, y) * ss(${SIGN[1]} + soft, ${SIGN[1]} - soft, y) + vec3(.05, .047, .042) * ss(.7, 1.6, y) * ss(5.5, 1.5, y)); }`)
        .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= open; reflectedLight.indirectSpecular *= open; reflectedLight.directDiffuse *= mix(1., open, .55); reflectedLight.directSpecular *= open;');
    });
    const o = new Mesh(new RingGeometry(0.001, EDGE + 0.02, 96, 12).rotateX(-Math.PI / 2), m); o.receiveShadow = true;
    return o;
  }

  /** The steps people sit on, the rail in front and the wall behind them. */
  private bowl() {
    const { first, step, low, rise } = RINGS, at: [number, number][] = [[EDGE, 0], [EDGE, 1], [EDGE + 0.12, 1], [EDGE + 0.12, low]];
    for (let i = 0; i < this.many.rows; i++) { const r = first + step * i - 0.12; at.push([r, low + rise * i], [r, low + rise * (i + 1)]); }
    const top = low + rise * this.many.rows; at.push([WALL, top], [WALL, 10]);
    // Each corner is there twice, so every step keeps its edge.
    const g = new LatheGeometry(at.flatMap(([r, y], i) => (i && i < at.length - 1 ? [new Vector2(r, y), new Vector2(r + 1e-4, y)] : [new Vector2(r, y)])), 128);
    const m = new ShaderMaterial({
      side: DoubleSide, uniforms: { ...this.shared, ...this.own },
      vertexShader: 'varying vec3 vAt; varying float vFar; void main() { vAt = position; vec4 e = modelViewMatrix * vec4(position, 1.); vFar = -e.z; gl_Position = projectionMatrix * e; }',
      fragmentShader: /* glsl */`${RING}${SEEN} varying float vFar;
        void main() { float chalk = ring(); vec3 n = normalize(cross(dFdx(vAt), dFdy(vAt))); if (dot(n, cameraPosition - vAt) < 0.) n = -n;
          float r = length(vAt.xz), a = atan(vAt.x, vAt.z), block = ${((Math.PI * 2) / AISLES).toFixed(5)}, off = abs(fract(a / block + .5) - .5) * block * r, stair = ss(.52, .48, off) * step(${(EDGE + 0.1).toFixed(2)}, r) * step(r, ${(WALL - 0.1).toFixed(2)});
          vec3 paint = mix(vec3(.10, .115, .125), vec3(.20, .22, .23), stair); float up = (vAt.y - ${low.toFixed(2)}) / ${rise.toFixed(2)}, front = step(abs(n.y), .5);
          if (r > ${(WALL - 0.1).toFixed(2)}) paint = vec3(.055, .062, .068) * (.7 + .3 * ss(.02, .05, abs(fract(a * 14.) - .5)));
          vec3 c = stands(vAt, n, paint * (.9 + .2 * n2(vec2(a * 40., up * 3.))));
          c += vec3(1., .80, .55) * .30 * stair * front * ss(.80, .84, fract(up)) * ss(.96, .92, fract(up)) * step(0., up) * ss(.08, .04, abs(off - .36)); // two small lights on every stair
          gl_FragColor = vec4(mix(hazy(c * uLit, vFar), vec3(.93), chalk), 1.); ${FINISH} }`,
    });
    return new Mesh(g, m);
  }

  private people(kinds: Mesh[]): Mesh[] {
    const { rows, share } = this.many, all = seats(rows, share), block = (Math.PI * 2) / AISLES, out: Mesh[] = [];
    const bodies = kinds.map(k => {
      const g = new BufferGeometry(), from = k.geometry, real = (name: string) => { const a = from.getAttribute(name), v = new Vector3(), n = new Float32Array(a.count * 3); for (let i = 0; i < a.count; i++) { v.fromBufferAttribute(a as BufferAttribute, i).multiply(k.scale).add(k.position).toArray(n, i * 3); } return new BufferAttribute(n, 3); };
      g.setIndex(from.index); g.setAttribute('position', real('position')); g.setAttribute('up', real('_up')); g.setAttribute('normal', from.getAttribute('normal')); g.setAttribute('color', from.getAttribute('color')); return g;
    });
    const m = new ShaderMaterial({
      uniforms: { ...this.shared, ...this.own, ...this.crowd }, vertexColors: true,
      vertexShader: /* glsl */`uniform float uTime, uCheer, uUp; attribute vec3 up; attribute vec4 iAt, iOwn; varying vec3 vC, vAt; varying float vFar;
        float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); } ${SEEN}
        vec3 real(vec3 c) { return c * (c * (c * .305306011 + .682171111) + .012522878); }
        void main() {
          float k = ss(iOwn.x * .75, iOwn.x * .75 + .25, uCheer), t = uTime + iOwn.y * 20.;
          vec3 p = mix(position, up, k); p.y += k * uUp * abs(sin(t * 5.2)) * .09;
          float lean = (sin(t * .45) + sin(t * .27 + 1.)) * .012 * p.y * (1. + k); p.x += lean; p.z += sin(t * .38) * .010 * p.y;
          float s = sin(iAt.w), c = cos(iAt.w); mat3 turn = mat3(c, 0., -s, 0., 1., 0., s, 0., c); vec3 n = turn * normal;
          vAt = turn * (p * iOwn.z) + iAt.xyz; vec3 paint = real(color) * mix(1., iOwn.w, .6); paint = mix(vec3(dot(paint, vec3(.3, .59, .11))), paint, .62); // muted, so nobody in the stands outshines the athlete
          vC = stands(vAt, n, paint * 1.25); vec4 e = viewMatrix * vec4(vAt, 1.); vFar = -e.z; gl_Position = projectionMatrix * e; }`,
      fragmentShader: `${RING}${SEEN} varying vec3 vC; varying float vFar; void main() { float chalk = ring(); gl_FragColor = vec4(mix(hazy(vC * uLit, vFar), vec3(.93), chalk), 1.); ${FINISH} }`,
    });
    for (let b = 0; b < AISLES; b++) {
      const here = all.filter(s => Math.floor(((Math.atan2(s.x, s.z) + Math.PI * 2) % (Math.PI * 2)) / block) === b), groups = new Map<number, Seat[]>();
      // Six of the ten in each block, so there's less to draw and neighbouring blocks still differ.
      here.forEach((s, i) => { const kind = (b * 3 + ((i * 7 + Math.floor(s.own * 5)) % 6)) % bodies.length; groups.set(kind, [...(groups.get(kind) ?? []), s]); });
      const middle = new Vector3(Math.sin((b + 0.5) * block) * 12.5, 2.8, Math.cos((b + 0.5) * block) * 12.5), round = new Sphere(middle, Math.max(...here.map(s => middle.distanceTo(new Vector3(s.x, s.y + 1, s.z)))) + 1.4);
      for (const [kind, list] of groups) {
        const g = new InstancedBufferGeometry(); g.index = bodies[kind].index; for (const [n, a] of Object.entries(bodies[kind].attributes)) g.setAttribute(n, a);
        g.instanceCount = list.length; g.boundingSphere = round;
        g.setAttribute('iAt', new InstancedBufferAttribute(new Float32Array(list.flatMap(s => [s.x, s.y, s.z, s.turn])), 4));
        g.setAttribute('iOwn', new InstancedBufferAttribute(new Float32Array(list.flatMap(s => [s.own, (s.own * 97) % 1, 0.94 + ((s.own * 53) % 1) * 0.12, 0.45 + ((s.own * 31) % 1) * 0.75])), 4));
        out.push(new Mesh(g, m));
      }
    }
    return out;
  }

  /** The sign that runs round the front of the stands. */
  private sign() {
    const m = new ShaderMaterial({
      side: BackSide, uniforms: { ...this.shared, ...this.own, ...this.led },
      vertexShader: 'varying vec3 vAt; varying vec2 vUv2; varying vec2 vSeen; void main() { vAt = (modelMatrix * vec4(position, 1.)).xyz; vUv2 = uv; gl_Position = projectionMatrix * viewMatrix * vec4(vAt, 1.); vSeen = gl_Position.xw; }',
      fragmentShader: `${RING} uniform sampler2D uText; uniform vec3 uTone; uniform float uPower, uSlide, uQuiet; varying vec2 vUv2; varying vec2 vSeen; void main() { float chalk = ring(); float k = texture2D(uText, vec2((1. - vUv2.x) * 4. + uSlide, vUv2.y)).r; if (uQuiet > 0.) k *= smoothstep(uQuiet - .08, uQuiet + .08, vSeen.x / vSeen.y * .5 + .5); gl_FragColor = vec4(mix((vec3(.010, .012, .014) + uTone * uPower * (k + .012)) * uLit, vec3(.93), chalk), 1.); ${FINISH} }`,
    });
    const o = new Mesh(new CylinderGeometry(EDGE - 0.02, EDGE - 0.02, SIGN[1] - SIGN[0], 128, 1, true), m); o.position.y = (SIGN[0] + SIGN[1]) / 2;
    return o;
  }
  private letters(text: string): Texture {
    const c = Object.assign(document.createElement('canvas'), { width: 2048, height: 69 }), x = c.getContext('2d')!;
    x.fillStyle = '#000'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#fff'; x.textBaseline = 'middle'; x.font = '800 40px "Anybody Variable", "Arial Black", sans-serif'; x.fontStretch = 'expanded';
    const wide = x.measureText(text).width + 150, n = Math.max(1, Math.floor(c.width / wide));
    for (let i = 0; i < n; i++) { const at = ((i + 0.5) * c.width) / n; x.textAlign = 'center'; x.fillText(text, at, 37); x.fillRect(at - c.width / n / 2 - 2, 16, 4, 38); }
    const t = new CanvasTexture(c); t.wrapS = RepeatWrapping; t.anisotropy = this.sharp;
    return t;
  }
  /** Changes what the sign says. */
  write(text: string, again = false) { if (text === this.words && !again) return; this.words = text; this.led.uText.value.dispose(); this.led.uText.value = this.letters(text); }
  /** The writing runs to the left. This puts it this far right of its usual place, as a share of a quarter of the way round. */
  set ahead(share: number) { this.led.uSlide.value = -share; }
  /** Leaves this much of the picture free of writing, from the left, because the page's own words are there. 0 to 1. */
  set quiet(share: number) { this.led.uQuiet.value = share; }
  /** Lights the sign up for a moment, and gets some of the people on their feet: 0 nobody, 1 everybody. */
  react(tone: Tone, cheer = 0) { this.goal = TONES[tone]; this.back = tone === 'calm' ? 0 : 1.1 + cheer * 1.6; this.wanted = this.calm ? 0 : cheer; }
  private wanted = 0;

  /** A ring of lamps over the platform, and the light you see hanging in the air under four of them. */
  private lamps() {
    const n = 16, r = 5.4, y = 6.1, at = Array.from({ length: n }, (_, i) => { const a = ((i + 0.5) / n) * Math.PI * 2; return new Vector3(Math.sin(a) * r, y, Math.cos(a) * r); });
    const g = new BufferGeometry().setFromPoints(at), glow = new ShaderMaterial({
      transparent: true, depthWrite: false, blending: AdditiveBlending, uniforms: { ...this.own, uSize: { value: 1 } },
      vertexShader: 'uniform float uSize; void main() { vec4 e = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * e; gl_PointSize = 1.5 * uSize / -e.z; }',
      fragmentShader: 'uniform float uLit; void main() { float d = length(gl_PointCoord - .5) * 2., k = pow(max(0., 1. - d), 3.); gl_FragColor = vec4(vec3(1., .94, .84) * (k * .5 + smoothstep(.13, .09, d) * 2.) * uLit, 1.); }',
    });
    const points = new Points(g, glow); points.frustumCulled = false; points.renderOrder = 4; this.glow = glow;
    const cones = [[-3.2, 3.4, 0.09], [3.4, -3.1, 0.06], [-3.6, -3.0, 0.06], [3.2, 3.3, 0.04]].map(([x, z, k]) => {
      const m = new ShaderMaterial({
        transparent: true, depthWrite: false, blending: AdditiveBlending, side: DoubleSide, uniforms: { ...this.own, uK: { value: k } },
        vertexShader: 'varying vec3 vN, vE; varying float vH; void main() { vH = uv.y; vec4 p = modelViewMatrix * vec4(position, 1.); vN = normalMatrix * normal; vE = -p.xyz; gl_Position = projectionMatrix * p; }',
        fragmentShader: 'uniform float uK, uLit; varying vec3 vN, vE; varying float vH; void main() { float f = abs(dot(normalize(vN), normalize(vE))); gl_FragColor = vec4(vec3(1., .95, .86) * pow(f, 2.4) * smoothstep(.02, .95, vH) * uK * uLit, 1.); }',
      });
      const from = new Vector3(x, y, z), to = new Vector3(0, -0.1, 0.1), o = new Mesh(new CylinderGeometry(0.16, 2.1, from.distanceTo(to), 48, 1, true), m);
      o.position.copy(from).add(to).multiplyScalar(0.5); o.quaternion.copy(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), from.clone().sub(to).normalize())); o.renderOrder = 5; this.beams.push(m);
      return o;
    });
    return [points, ...cones];
  }
  private glow!: ShaderMaterial;
  /** `size` is how many pixels one metre is, one metre away. */
  scale(size: number) { this.glow.uniforms.uSize.value = size; }

  show(side: 1 | -1 | 0, lit: number) { this.group.visible = side !== 0; if (side) this.own.uSide.value = side; this.own.uLit.value = lit; for (const o of this.group.children) if (o.renderOrder >= 4) o.visible = lit > 0.02 && side === 1; }
  tick(dt: number) {
    if (this.back > 0 && (this.back -= dt) <= 0) { this.goal = TONES.calm; this.wanted = 0; }
    const near = 1 - Math.exp(-6 * dt), u = this.led; u.uTone.value.lerp(this.goal[0], near); u.uPower.value += (this.goal[1] - u.uPower.value) * near;
    if (!this.calm) u.uSlide.value = (u.uSlide.value + dt * 0.012) % 1;
    const c = this.crowd.uCheer; c.value += (this.wanted - c.value) * (1 - Math.exp(-(this.wanted > c.value ? 3.4 : 1.6) * dt)); this.crowd.uUp.value = Math.min(1, c.value * 1.5);
  }
}
