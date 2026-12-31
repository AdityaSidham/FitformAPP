// The athlete. One mesh, posed bone by bone from a Posture. The red marks and the see-through blue body are drawn by the shader.
import { BackSide, Color, DoubleSide, FrontSide, Group, Matrix4, MeshBasicMaterial, MeshDepthMaterial, MeshPhysicalMaterial, RGBADepthPacking, SkinnedMesh, ShaderChunk, Vector3, Vector4, type Bone, type BufferGeometry, type Material, type Skeleton as ThreeSkeleton, type Texture } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { folder } from '../folder';
import { picture } from './rooms';
import { Surface } from '../engine/contact';
import { outline, refine } from './refine';
import { rising } from './rise';
import { along, BONES, REST, type BoneName, type Build, type Posture } from '../engine/skeleton';

/** How the main light's shadows measure depth: near times far, over far minus near. The stage sets it for each room. */
export const DEPTH = { value: 2.33 };
export const CHALK = new Color('#e9edec'), RUBBER = new Color('#242b2f'), RED = new Color('#d6202e'), BLUE = new Color('#1d5fd1');
const MARKS = 6, NONE = -1;

/** A red mark: a place on the body, in the starting pose, and how far it spreads. */
export interface Mark { at: Vector3; size: number }

const files = new Map<Build, Promise<SkinnedMesh>>();
function load(build: Build): Promise<SkinnedMesh> {
  if (!files.has(build)) files.set(build, new GLTFLoader().loadAsync(`${folder('body')}/${build}.glb`).then(g => {
    let mesh: SkinnedMesh | undefined;
    g.scene.traverse(o => { if (o instanceof SkinnedMesh) mesh = o; });
    if (!mesh) throw new Error(`${build}.glb has no body in it`);
    mesh.userData.simple = mesh.geometry; mesh.geometry = refine(mesh.geometry);
    return mesh;
  }));
  return files.get(build)!;
}

const NOISE = /* glsl */`
float hash3(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float grain(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z); }
float ss(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0., 1.); return k * k * (3. - 2. * k); }
`;

/** Light goes a little way into skin and comes out redder, so shadows end softly and warmly there. */
const SOFT = `float ofSkin = 0., ofCloth = 0.; vec3 calm = vec3(0.);
vec3 soften(vec3 n, vec3 l) {
  if (ofSkin < .01) return vec3(saturate(dot(n, l)));
  vec3 w = vec3(.62, .52, .48) * ofSkin, d = vec3(dot(mix(n, calm, .65 * ofSkin), l), dot(mix(n, calm, .4 * ofSkin), l), dot(mix(n, calm, .3 * ofSkin), l)); // red light spreads furthest, so it sees the fewest bumps
  return pow(clamp((d + w) / (1. + w), 0., 1.), vec3(1. + .75 * ofSkin));
}
${ShaderChunk.lights_physical_pars_fragment.replace(/reflectedLight\.directDiffuse \+= irradiance \*(?= diffuseBRDF)/, 'reflectedLight.directDiffuse += soften( geometryNormal, directLight.direction ) * directLight.color *')}`;
/** Shadows that fall on the body itself: twice the samples, and never quite black on skin, because light has gone through it.
    On skin they also start 3 cm further in, so a cheek turns away from the light smoothly instead of being cut by its own shadow. */
const SHADE = 'calm = nonPerturbedNormal;\n' + ShaderChunk.lights_fragment_begin.replace(/getShadow\( spotShadowMap[^;]*?\) (?=: 1\.0)/, 'shade( spotShadowMap[ i ], spotLightShadow, vSpotLightCoord[ i ] ) ');
const SHADE_WITH = /* glsl */`
#if NUM_SPOT_LIGHT_SHADOWS > 0
uniform float uDepth;
float shade(sampler2DShadow map, SpotLightShadow l, vec4 at) { float k = l.shadowIntensity * (1. - .36 * ofSkin); at.z -= ofSkin * .03 * uDepth / at.w; return .5 * (getShadow(map, l.shadowMapSize, k, l.shadowBias, l.shadowRadius * .7, at) + getShadow(map, l.shadowMapSize, k, l.shadowBias, l.shadowRadius * 2.2, at)); }
#endif`;
/** Threads up close: a fine weave that fades before it could shimmer. */
const WEAVE = /* glsl */`
float weave(vec2 p) { vec2 q = p * vec2(900., 450.) * 3.14159; float far = max(fwidth(q.x), fwidth(q.y)); return (sin(q.x + q.y) * sin(q.x - q.y)) * clamp(1.4 - far * 1.1, 0., 1.); }`;

/** Cuts the body off below the waist, in its starting pose. The arms may hang lower, so they stay. */
const CUT_VERTEX = (n: number) => /* glsl */`uniform float uScale, uArm[${n}]; varying vec3 vRest; varying float vArm;`, CUT_AT = /* glsl */`
vRest = position * uScale;
vArm = uArm[int(skinIndex.x)] * skinWeight.x + uArm[int(skinIndex.y)] * skinWeight.y + uArm[int(skinIndex.z)] * skinWeight.z + uArm[int(skinIndex.w)] * skinWeight.w;`;
const CUT = 'if (vRest.y < uCut && vArm < .5) discard;';

const pictures = new Map<string, Promise<Texture>>();
const look = (name: string, colour = false, wide?: number) => { const k = `${name} ${wide}`; if (!pictures.has(k)) pictures.set(k, picture(`${folder('body')}/${name}.webp`, colour, 4, wide)); return pictures.get(k)!; };
interface Paint { skin: Texture; bumps: Texture; rough: Texture }

/** `small` takes a quarter of the memory for the skin, for phones and small computers. */
export interface Look { build?: Build; ghost?: boolean; small?: boolean }

export class Athlete {
  readonly group = new Group();
  readonly mesh: SkinnedMesh;
  private bones: Bone[]; private simple: BufferGeometry; private round: BufferGeometry;
  private rest: Record<BoneName, Vector3>;
  private u: Record<string, { value: unknown }>;

  static async make({ build = 'man', ghost = false, small = false }: Look = {}) {
    const wide = small ? 2048 : undefined;
    const [body, skin, bumps, rough] = await Promise.all([load(build), ...(ghost ? [] : [look(`${build}-skin`, true, wide), look(`${build}-bumps`, false, wide), look(`${build}-rough`)])]);
    return new Athlete(body, build, ghost, ghost ? undefined : { skin, bumps, rough });
  }

  private constructor(source: SkinnedMesh, readonly build: Build, readonly ghost: boolean, paint?: Paint) {
    this.rest = REST[build]; this.simple = source.userData.simple as BufferGeometry; this.round = source.geometry;
    const mesh = (this.mesh = new SkinnedMesh(source.geometry));
    const order = source.skeleton.bones.map(b => b.name), bones = source.skeleton.bones.map(b => { const c = b.clone(false); c.matrixAutoUpdate = false; c.matrixWorldAutoUpdate = false; return c; });
    const skeleton = new (source.skeleton.constructor as new (b: Bone[], i: Matrix4[]) => ThreeSkeleton)(bones, source.skeleton.boneInverses);
    this.bones = BONES.map(b => bones[order.indexOf(b.replace('.', '_'))]);
    mesh.add(...bones);
    mesh.bind(skeleton, new Matrix4());
    mesh.frustumCulled = false;
    mesh.castShadow = !ghost; mesh.receiveShadow = !ghost;
    const size = source.skeleton.boneInverses[0].elements[0];
    this.u = {
      uScale: { value: size }, uMarks: { value: Array.from({ length: MARKS }, () => new Vector4(0, 0, 0, 0)) }, uRed: { value: RED },
      uArm: { value: Float32Array.from(bones, b => (/^(upperArm|foreArm|hand|finger|thumb)/i.test(b.name) ? 1 : 0)) }, uCut: { value: NONE }, uShow: { value: 1 }, uGhost: { value: ghost ? 1 : 0 }, uDepth: DEPTH,
    };
    mesh.material = this.surface(paint);
    const cut = (m: Material) => { m.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, this.u);
      shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>\n${CUT_VERTEX(bones.length)}`).replace('#include <begin_vertex>', `#include <begin_vertex>${CUT_AT}`);
      shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uCut; varying vec3 vRest; varying float vArm;').replace('void main() {', `void main() {\n${CUT}`); if (!ghost) rising(shader, false);
    }; return m; };
    if (!ghost) mesh.customDepthMaterial = cut(new MeshDepthMaterial({ depthPacking: RGBADepthPacking }));
    mesh.updateMorphTargets();
    this.group.add(mesh);
    if (ghost) { // fill in its depth first, so only the front of the see-through body shows
      const front = new SkinnedMesh(source.geometry, cut(new MeshBasicMaterial({ colorWrite: false })));
      front.bind(skeleton, new Matrix4()); front.frustumCulled = false; front.renderOrder = 1; mesh.renderOrder = 2;
      this.group.add(front);
    }
  }

  /** With a quarter of the triangles. On a screen as small as a phone's nobody sees the difference. */
  set plain(v: boolean) { const shape = v ? this.simple : this.round; if (this.mesh.geometry !== shape) for (const o of this.group.children) (o as SkinnedMesh).geometry = shape; }

  private surface(paint?: Paint) {
    const m = new MeshPhysicalMaterial(this.ghost
      ? { color: BLUE, roughness: 0.35, transparent: true, depthWrite: true, side: FrontSide, clearcoat: 0.4 }
      : { map: paint!.skin, normalMap: paint!.bumps, roughnessMap: paint!.rough, roughness: 1, specularIntensity: 0.6, side: DoubleSide, shadowSide: BackSide });
    m.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, this.u);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${CUT_VERTEX(this.mesh.skeleton.bones.length)}`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>${CUT_AT}`);
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\nuniform float uShow, uGhost, uCut; uniform vec4 uMarks[${MARKS}]; uniform vec3 uRed; varying vec3 vRest; varying float vArm;\n${NOISE}`)
        .replace('#include <lights_physical_pars_fragment>', `${SOFT}${WEAVE}`).replace('#include <shadowmap_pars_fragment>', `#include <shadowmap_pars_fragment>${SHADE_WITH}`).replace('#include <lights_fragment_begin>', SHADE)
        .replace('#include <color_fragment>', /* glsl */`#include <color_fragment>
          ${this.ghost ? '' : 'vec3 kind = texture2D(roughnessMap, vRoughnessMapUv).rgb; ofSkin = kind.r; ofCloth = kind.b; float thread = weave(vMapUv) * ofCloth; diffuseColor.rgb *= 1. + .12 * thread;'}
          float speck = grain(vRest * 420.), dust = grain(vRest * 38.);
          ${CUT}
          ${this.ghost ? '' : 'if (!gl_FrontFacing && uCut < -.4 && uRise > 9.) discard;'}
          if (uShow < .985 && hash3(floor(vRest * 260.)) * .98 > uShow) discard;
          float hot = 0.;
          for (int i = 0; i < ${MARKS}; i++) if (uMarks[i].w != 0.) { float d = distance(vRest, uMarks[i].xyz) / abs(uMarks[i].w); hot = max(hot, ss(1., .25, d + (dust - .5) * .5 + (speck - .5) * .25)); }
          diffuseColor.rgb = mix(diffuseColor.rgb, uRed, hot);`)
        .replace('#include <aomap_fragment>', '#include <aomap_fragment>\nreflectedLight.indirectDiffuse *= 1. + .3 * ofSkin;')
        .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += uRed * hot * .55;')
        .replace('#include <opaque_fragment>', `float rimGlow = pow(1. - saturate(dot(normalize(vViewPosition), normal)), 2.2);\nif (uGhost > .5) { outgoingLight += diffuseColor.rgb * rimGlow * 1.6; diffuseColor.a *= .34 + .6 * rimGlow; }\n${this.ghost ? '' : 'outgoingLight += diffuseColor.rgb * ofCloth * pow(1. - saturate(dot(normalize(vViewPosition), normal)), 3.) * dot(reflectedLight.directDiffuse + reflectedLight.indirectDiffuse, vec3(1.)) * .9; if (!gl_FrontFacing) outgoingLight = mix(vec3(.055, .07, .08), vec3(.93, .97, 1.) * 1.5, uGlow);'}\n#include <opaque_fragment>`); if (!this.ghost) rising(shader);
    };
    return m;
  }

  /** The skin as numbers, for keeping weights outside it. */
  body(): Surface {
    return new Surface(this.build, { ...outline(this.simple, this.round, this.u.uScale.value as number), names: this.mesh.skeleton.bones.map(b => b.name) });
  }

  private m = new Matrix4(); private pull = new Matrix4(); private back = new Matrix4();
  /** Puts every bone where the posture says. */
  pose({ at, turn, stretch }: Posture) {
    this.group.updateMatrixWorld();
    BONES.forEach((name, i) => {
      const bone = this.bones[i], s = stretch[name];
      this.m.makeRotationFromQuaternion(turn[name]);
      if (s !== 1) { // longer along the limb, no thicker
        const d = along(name, this.rest), k = s - 1;
        this.pull.set(1 + k * d.x * d.x, k * d.x * d.y, k * d.x * d.z, 0, k * d.x * d.y, 1 + k * d.y * d.y, k * d.y * d.z, 0, k * d.x * d.z, k * d.y * d.z, 1 + k * d.z * d.z, 0, 0, 0, 0, 1);
        this.m.multiply(this.pull);
      }
      this.m.setPosition(at[name]);
      bone.matrixWorld.multiplyMatrices(this.back.copy(this.group.matrixWorld), this.m);
    });
    this.mesh.skeleton.update();
  }

  set marks(list: Mark[]) {
    (this.u.uMarks.value as Vector4[]).forEach((m, i) => { const k = list[i]; if (k) m.set(k.at.x, k.at.y, k.at.z, k.size); else m.set(0, 0, 0, 0); });
  }
  /** How much of the legs to draw: 1 is all of them, and 0 stops at the waist with a clean edge. */
  set legs(k: number) { this.u.uCut.value = k > 0.99 ? NONE : (1 - k) * (this.rest.hips.y + 0.01); }
  /** 0 is open and 1 is shut. Relaxed eyelids rest a little below wide open. */
  set eyes(shut: number) { if (this.mesh.morphTargetInfluences) this.mesh.morphTargetInfluences[0] = 0.16 + 0.84 * shut; }
  set show(k: number) { this.u.uShow.value = k; this.group.visible = k > 0.01; }
}
