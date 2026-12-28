// What both rooms share: the ring that carries one room in over the other, and the marks on the floor.
import { NoColorSpace, SRGBColorSpace, Texture, TextureLoader, type Group, type IUniform, type Material, type Vector4, type WebGLProgramParametersWithUniforms } from 'three';

export type Room = 'hall' | 'studio';
/** Values the stage keeps up to date for both rooms. */
export interface Shared { uRing: IUniform<number>; uTime: IUniform<number>; uBlobs: IUniform<Vector4[]> }
export interface Place {
  readonly group: Group;
  /** Everything it needs has arrived. */
  readonly ready: Promise<void>;
  /** Which side of the ring it's on (1 inside, -1 outside, 0 gone) and how bright its lights are. */
  show(side: 1 | -1 | 0, lit: number): void;
  tick(dt: number): void;
}
export const BLOBS = 10;

/** Small helpers for the shaders. `ss` also works with its ends swapped. */
export const MATHS = /* glsl */`
  float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); }
  float h2(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
  float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }`;

/** Leaves out what's on the other side of the ring, and draws the chalk it pushes along. */
export const RING = /* glsl */`
  uniform float uRing, uTime, uSide, uLit; varying vec3 vAt;
  ${MATHS}
  float ringAt(vec3 p) { return length(p.xz) + p.y * .8 + .25 * n2(vec2(atan(p.x, p.z) * 3., uTime * 2.)); }
  float ring() { if (uRing > 90.) return 0.; float d = ringAt(vAt) - uRing; if (d * uSide > 0.) discard; return exp(-25. * d * d) * .85; }`;

/** The dark spots where the athlete and the weight come close to the floor. */
export const TOUCH = /* glsl */`
  uniform vec4 uBlobs[${BLOBS}];
  float touch(vec3 p) { float open = 1.; for (int i = 0; i < ${BLOBS}; i++) { vec3 d = uBlobs[i].xyz - p; float r2 = uBlobs[i].w * uBlobs[i].w; open *= 1. - .82 * r2 / (dot(d, d) + r2) * step(1e-5, r2); } return open; }`;

/** A ring of angles around the athlete, painted on the floor like the scale of a protractor. Gives how much paint there is. */
export const SCALE = /* glsl */`
  float scale(vec2 p, float r, float wide) {
    float d = length(p), e = fwidth(d) + 1e-4, a = degrees(atan(p.x, p.y)), da = e / max(d, .1) * 57.3;
    float five = abs(fract(a / 5. + .5) - .5) * 5., near = floor(a / 5. + .5), big = mod(abs(near), 9.) < .5 ? 1. : mod(abs(near), 3.) < .5 ? .55 : .28;
    float line = ss(wide + e, wide - e, abs(d - r)), tick = ss(.28 + da, .28 - da, five) * step(r, d) * ss(r + big * .3 + e, r + big * .3 - e, d);
    return max(line, tick);
  }`;

export type Own = { uSide: IUniform<number>; uLit: IUniform<number> };
/** Puts a material behind the ring. `edit` changes the rest of its shader. */
export function ringed<M extends Material>(m: M, shared: Shared, own: Own, edit?: (s: WebGLProgramParametersWithUniforms) => void): M {
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, { uRing: shared.uRing, uTime: shared.uTime }, own);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vAt;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvAt = (modelMatrix * vec4(position, 1.)).xyz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\n${RING}`).replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nfloat chalk = ring();');
    edit?.(s);
  };
  m.customProgramCacheKey = () => m.name;
  return m;
}

/** Gets a file, and unpacks it if it's packed. Some servers already unpack it on the way. */
export async function unpacked(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const raw = await r.arrayBuffer(), b = new Uint8Array(raw);
  return b[0] === 0x1f && b[1] === 0x8b ? new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : raw;
}
/** Pictures that aren't on the graphics card yet. */
export const fresh: Texture[] = [];
/** A picture for the graphics card. It's unpacked in the background: left to the graphics card's first use of it, that would hold up the whole page. `wide` makes it smaller. */
export async function picture(url: string, colour = false, sharp = 1, wide?: number): Promise<Texture> {
  let t: Texture;
  try { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); t = new Texture(await createImageBitmap(await r.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none', ...(wide && { resizeWidth: wide, resizeQuality: 'high' }) })); }
  catch { t = await new TextureLoader().loadAsync(url); } // browsers without that
  t.flipY = false; t.colorSpace = colour ? SRGBColorSpace : NoColorSpace; t.anisotropy = sharp; t.needsUpdate = true; fresh.push(t); return t;
}
