// The athlete. One mesh, posed bone by bone from a Posture. The red marks and the see-through blue body are drawn by the shader.
import { Color, FrontSide, Group, Matrix4, MeshBasicMaterial, MeshPhysicalMaterial, SkinnedMesh, SRGBColorSpace, TextureLoader, Vector3, Vector4, type Bone, type Skeleton as ThreeSkeleton, type Texture } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BONES, REST, type BoneName, type Build, type Posture } from '../engine/skeleton';

export const CHALK = new Color('#e9edec'), RUBBER = new Color('#242b2f'), RED = new Color('#d6202e'), BLUE = new Color('#1d5fd1');
const MARKS = 6;

/** A red mark: a place on the body, in the starting pose, and how far it spreads. */
export interface Mark { at: Vector3; size: number }

const files = new Map<Build, Promise<SkinnedMesh>>();
function load(build: Build): Promise<SkinnedMesh> {
  if (!files.has(build)) files.set(build, new GLTFLoader().loadAsync(`${import.meta.env.BASE_URL}body/${build}.glb`).then(g => {
    let mesh: SkinnedMesh | undefined;
    g.scene.traverse(o => { if (o instanceof SkinnedMesh) mesh = o; });
    if (!mesh) throw new Error(`${build}.glb has no body in it`);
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

const pictures = new Map<string, Promise<Texture>>();
function picture(name: string, colour = false): Promise<Texture> {
  if (!pictures.has(name)) pictures.set(name, new TextureLoader().loadAsync(`${import.meta.env.BASE_URL}body/${name}.webp`).then(t => {
    if (colour) t.colorSpace = SRGBColorSpace;
    t.flipY = false; t.anisotropy = 4;
    return t;
  }));
  return pictures.get(name)!;
}
interface Paint { skin: Texture; bumps: Texture; rough: Texture }

export interface Look { build?: Build; ghost?: boolean }

export class Athlete {
  readonly group = new Group();
  readonly mesh: SkinnedMesh;
  private bones: Bone[];
  private rest: Record<BoneName, Vector3>;
  private u: Record<string, { value: unknown }>;

  static async make({ build = 'man', ghost = false }: Look = {}) {
    const [body, skin, bumps, rough] = await Promise.all([load(build), ...(ghost ? [] : [picture(`${build}-skin`, true), picture(`${build}-bumps`), picture(`${build}-rough`)])]);
    return new Athlete(body, build, ghost, ghost ? undefined : { skin, bumps, rough });
  }

  private constructor(source: SkinnedMesh, readonly build: Build, readonly ghost: boolean, paint?: Paint) {
    this.rest = REST[build];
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
      uSeen: { value: new Float32Array(bones.length).fill(1) }, uShow: { value: 1 }, uGhost: { value: ghost ? 1 : 0 },
    };
    mesh.material = this.surface(paint);
    mesh.updateMorphTargets();
    this.group.add(mesh);
    if (ghost) { // fill in its depth first, so only the front of the see-through body shows
      const front = new SkinnedMesh(source.geometry, new MeshBasicMaterial({ colorWrite: false }));
      front.bind(skeleton, new Matrix4()); front.frustumCulled = false; front.renderOrder = 1; mesh.renderOrder = 2;
      this.group.add(front);
    }
  }

  private surface(paint?: Paint) {
    const m = new MeshPhysicalMaterial(this.ghost
      ? { color: BLUE, roughness: 0.35, transparent: true, depthWrite: true, side: FrontSide, clearcoat: 0.4 }
      : { map: paint!.skin, normalMap: paint!.bumps, roughnessMap: paint!.rough, roughness: 1, specularIntensity: 0.6, side: FrontSide });
    m.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, this.u);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\nuniform float uScale, uSeen[${this.bones.length}]; varying vec3 vRest; varying float vSeen;`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>\nvRest = position * uScale;\nvSeen = uSeen[int(skinIndex.x)] * skinWeight.x + uSeen[int(skinIndex.y)] * skinWeight.y + uSeen[int(skinIndex.z)] * skinWeight.z + uSeen[int(skinIndex.w)] * skinWeight.w;`);
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\nuniform float uShow, uGhost; uniform vec4 uMarks[${MARKS}]; uniform vec3 uRed; varying vec3 vRest; varying float vSeen;\n${NOISE}`)
        .replace('#include <color_fragment>', /* glsl */`#include <color_fragment>
          float speck = grain(vRest * 420.), dust = grain(vRest * 38.);
          if (min(vSeen, uShow) < .985 && hash3(floor(vRest * 260.)) * .98 > min(vSeen, uShow)) discard;
          float hot = 0.;
          for (int i = 0; i < ${MARKS}; i++) if (uMarks[i].w != 0.) { float d = distance(vRest, uMarks[i].xyz) / abs(uMarks[i].w); hot = max(hot, ss(1., .25, d + (dust - .5) * .5 + (speck - .5) * .25)); }
          diffuseColor.rgb = mix(diffuseColor.rgb, uRed, hot);`)
        .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += uRed * hot * .55;')
        .replace('#include <opaque_fragment>', `float rimGlow = pow(1. - saturate(dot(normalize(vViewPosition), normal)), 2.2);\nif (uGhost > .5) { outgoingLight += diffuseColor.rgb * rimGlow * 1.6; diffuseColor.a *= .34 + .6 * rimGlow; }\n#include <opaque_fragment>`);
    };
    return m;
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
  /** 0 to 1 for each bone: how sure we are about where it is. Unsure limbs crumble away. */
  sure(of: (bone: BoneName) => number) {
    const names = this.mesh.skeleton.bones.map(b => b.name), list = this.u.uSeen.value as Float32Array;
    for (const b of BONES) list[names.indexOf(b.replace('.', '_'))] = of(b);
  }
  /** 0 is open and 1 is shut. Relaxed eyelids rest a little below wide open. */
  set eyes(shut: number) { if (this.mesh.morphTargetInfluences) this.mesh.morphTargetInfluences[0] = 0.16 + 0.84 * shut; }
  set show(k: number) { this.u.uShow.value = k; this.group.visible = k > 0.01; }
}

const lines = new Map<string, Vector3>();
/** The direction a limb runs in the starting pose. */
function along(name: BoneName, rest: Record<BoneName, Vector3>): Vector3 {
  const [part, side] = name.split('.'), key = name + rest['hips'].y;
  if (!lines.has(key)) {
    const ends: Record<string, [string, string]> = { upperArm: ['upperArm', 'foreArm'], upperArm2: ['upperArm', 'foreArm'], foreArm: ['foreArm', 'hand'], foreArm2: ['foreArm', 'hand'], thigh: ['thigh', 'shin'], thigh2: ['thigh', 'shin'], shin: ['shin', 'foot'], shin2: ['shin', 'foot'] };
    const e = ends[part];
    lines.set(key, e ? rest[`${e[1]}.${side}` as BoneName].clone().sub(rest[`${e[0]}.${side}` as BoneName]).normalize() : new Vector3(0, 1, 0));
  }
  return lines.get(key)!;
}
