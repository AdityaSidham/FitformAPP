// What the tracker sees, drawn on the athlete: a point on every joint and lines between them.
import { BufferAttribute, BufferGeometry, Group, Points, ShaderMaterial } from 'three';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import type { BoneName, Posture } from '../engine/skeleton';

/** From the feet up, which is the order they light up in. */
const JOINTS = ['foot.L', 'foot.R', 'shin.L', 'shin.R', 'thigh.L', 'thigh.R', 'hand.L', 'hand.R', 'foreArm.L', 'foreArm.R', 'upperArm.L', 'upperArm.R', 'head'] as BoneName[];
const LINKS = ([['foot.L', 'shin.L'], ['foot.R', 'shin.R'], ['shin.L', 'thigh.L'], ['shin.R', 'thigh.R'], ['thigh.L', 'thigh.R'], ['thigh.L', 'upperArm.L'], ['thigh.R', 'upperArm.R'], ['hand.L', 'foreArm.L'], ['hand.R', 'foreArm.R'], ['foreArm.L', 'upperArm.L'], ['foreArm.R', 'upperArm.R'], ['upperArm.L', 'upperArm.R']] as [BoneName, BoneName][]).map(([a, b]) => [JOINTS.indexOf(a), JOINTS.indexOf(b)]);
const clamp = (x: number) => Math.min(1, Math.max(0, x));

export class Marks {
  readonly group = new Group();
  private at = new Float32Array(JOINTS.length * 3); private lit = new Float32Array(JOINTS.length); private links = new Float32Array(LINKS.length * 6);
  private dots: Points; private lines: LineSegments2;

  constructor() {
    const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(this.at, 3)); g.setAttribute('lit', new BufferAttribute(this.lit, 1));
    this.dots = new Points(g, new ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, uniforms: { uSize: { value: 18 }, uClear: { value: 1 } },
      vertexShader: 'attribute float lit; uniform float uSize; varying float vLit; void main() { vLit = lit; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); gl_PointSize = uSize * (lit < 1. ? 2.4 - 1.4 * lit : 1.); }',
      // White with a dark rim, so it shows on a light shirt and on a dark floor. A new point starts as a wide ring that closes in on the joint.
      fragmentShader: 'uniform float uClear; varying float vLit; void main() { if (vLit <= 0.) discard; float d = length(gl_PointCoord - .5) * 2., e = fwidth(d) * 1.2, far = mix(.98, .0, vLit); float ring = smoothstep(far - .16 - e, far - .16, d) * smoothstep(far + e, far, d) * step(.01, 1. - vLit), dot = smoothstep(.62 + e, .62, d) * smoothstep(.55, 1., vLit), rim = smoothstep(.86 + e, .86, d) * smoothstep(.55, 1., vLit); float a = max(ring, rim * .8); if (a < .01) discard; gl_FragColor = vec4(vec3(mix(ring, 1., dot)), max(a, dot) * uClear); }',
    }));
    this.lines = new LineSegments2(new LineSegmentsGeometry(), new LineMaterial({ color: '#fff', linewidth: 2.4, transparent: true, depthTest: false, toneMapped: false }));
    this.dots.renderOrder = 11; this.lines.renderOrder = 10; this.dots.frustumCulled = this.lines.frustumCulled = false;
    this.group.add(this.dots, this.lines); this.group.visible = false;
  }
  /** How many pixels a point has across. */
  size = 18;

  /** `found` lights the points one by one from the feet up. `clear` is how much of them shows. With no body around them they're `bare`, and bigger. */
  update(p: Posture, found: number, clear = 1, bare = false) {
    this.group.visible = found > 0.001 && clear > 0.001; if (!this.group.visible) return; const u = (this.dots.material as ShaderMaterial).uniforms, line = this.lines.material as LineMaterial; u.uSize.value = this.size * (bare ? 1.55 : 1); u.uClear.value = clear; line.linewidth = (this.size / 7.5) * (bare ? 1.55 : 1);
    JOINTS.forEach((b, i) => { const v = p.at[b]; this.at[i * 3] = v.x; this.at[i * 3 + 1] = v.y + (b === 'head' ? 0.1 : 0); this.at[i * 3 + 2] = v.z; this.lit[i] = clamp((found * 1.4 - (i / JOINTS.length) * 0.8) / 0.32); });
    const g = this.dots.geometry; g.attributes.position.needsUpdate = g.attributes.lit.needsUpdate = true;
    // A line grows from the lower joint to the upper one once both are found.
    LINKS.forEach(([a, b], i) => { const k = clamp(Math.min(this.lit[a], this.lit[b]) * 1.6 - 0.6); for (let c = 0; c < 3; c++) { const from = this.at[a * 3 + c]; this.links[i * 6 + c] = from; this.links[i * 6 + 3 + c] = from + (this.at[b * 3 + c] - from) * k; } });
    this.lines.geometry.setPositions(this.links); line.opacity = 0.85 * clamp(found * 3) * clear;
  }
}
