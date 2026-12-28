// The room for training without weights: an old gymnasium in the morning. Its light was worked out beforehand
// (tools/rooms/gym.py), except for the sun, which is live so the athlete can stand in it and cast a shadow.
import { type BufferGeometry, CircleGeometry, DoubleSide, Group, type IUniform, type Material, Mesh, MeshBasicMaterial, MeshStandardMaterial, NoColorSpace, RepeatWrapping, ShaderChunk, SRGBColorSpace, TextureLoader, type Texture } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import GYM from './gym.json';
import { type Own, type Place, type Shared, SCALE, TOUCH, picture, ringed, unpacked } from './rooms';

/** Turns stored light back into real light. The square root was taken so dark parts stay smooth. */
const LIGHT = (v: string) => `(${v} * ${v} * ${GYM.top.toFixed(2)})`;

export class Gym implements Place {
  readonly group = new Group();
  readonly ready: Promise<void>;
  private own: Own = { uSide: { value: 1 }, uLit: { value: 1 } };
  /** The room as the athlete sees it, for reflections on the floor. */
  private seen: { uAround: IUniform<number> } = { uAround: { value: 1 } };

  constructor(private shared: Shared, private sharp: number) { this.group.visible = false; this.ready = this.load().catch(e => { console.warn('gym:', e); this.plain(); }); }

  private async load() {
    const at = `${import.meta.env.BASE_URL}room/`, files = new TextureLoader(), get = async (name: string, colour = false) => { const t = await files.loadAsync(at + name); t.colorSpace = colour ? SRGBColorSpace : NoColorSpace; t.channel = colour ? 0 : 1; return picture(t, this.sharp); };
    const [file, walls, light, planks] = await Promise.all([unpacked(`${at}gym.glb.gz`).then(b => new GLTFLoader().parseAsync(b, '')), get('gym-walls.webp'), get('gym-floor.webp'), get('planks.webp', true)]);
    walls.flipY = light.flipY = false; planks.wrapS = planks.wrapT = RepeatWrapping;
    const part = (name: string, m: Material) => { const from = file.scene.getObjectByName(name) as Mesh<BufferGeometry>, o = new Mesh(from.geometry, m); o.position.copy(from.position); o.scale.copy(from.scale); this.group.add(o); return o; };
    const things = this.things(); part('things', things).castShadow = true; part('panes', things); part('walls', this.walls(walls)); part('floor', this.planks(planks, light)).receiveShadow = true;
  }

  /** Something to stand on when the room can't be fetched. */
  private plain() { const o = new Mesh(new CircleGeometry(12, 64).rotateX(-Math.PI / 2), ringed(Object.assign(new MeshStandardMaterial({ color: '#c8c2b4', roughness: 0.8 }), { name: 'plain floor' }), this.shared, this.own)); o.receiveShadow = true; this.group.add(o); }

  private things() {
    const m = new MeshBasicMaterial({ vertexColors: true, side: DoubleSide }); m.name = 'gym things';
    return ringed(m, this.shared, this.own, s => {
      s.vertexShader = s.vertexShader.replace('#include <color_vertex>', `vColor = vec4(${LIGHT('color')}, 1.);`);
      s.fragmentShader = s.fragmentShader.replace('#include <color_fragment>', 'diffuseColor.rgb = mix(vColor.rgb * uLit, vec3(.93), chalk);');
    });
  }
  private walls(light: Texture) {
    const m = new MeshBasicMaterial({ map: light }); m.name = 'gym walls'; m.dithering = true;
    return ringed(m, this.shared, this.own, s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', `vec3 kept = texture2D(map, vMapUv).rgb; diffuseColor.rgb = mix(${LIGHT('kept')} * uLit, vec3(.93), chalk);`); });
  }
  private planks(map: Texture, light: Texture) {
    const m = new MeshStandardMaterial({ lightMap: light, roughness: 0.34 }); m.name = 'gym floor';
    return ringed(m, this.shared, this.own, s => {
      Object.assign(s.uniforms, { uBlobs: this.shared.uBlobs, uPlanks: { value: map }, ...this.seen });
      // The stored light has everything but the sun, so the lamps that only shape the athlete stay off the floor.
      const lights = ShaderChunk.lights_fragment_begin.replaceAll('NUM_DIR_LIGHTS', '0').replaceAll('NUM_HEMI_LIGHTS', '0').replace('getAmbientLightIrradiance( ambientLightColor )', 'vec3( 0. )');
      const kept = ShaderChunk.lights_fragment_maps.replace('irradiance += getIBLIrradiance( geometryNormal );', '').replace('lightMapTexel.rgb * lightMapIntensity', `${LIGHT('lightMapTexel.rgb')} * PI * uLit`);
      s.fragmentShader = s.fragmentShader.replace('varying vec3 vAt;', `varying vec3 vAt; uniform sampler2D uPlanks; uniform float uAround; ${TOUCH} `).replace('#include <clipping_planes_pars_fragment>', `#include <clipping_planes_pars_fragment>\n${SCALE}`)
        .replace('#include <color_fragment>', /* glsl */`
          vec3 wood = texture2D(uPlanks, vAt.xz / vec2(2., 3.)).rgb; wood *= .94 + .12 * n2(vAt.xz * .6);
          float mark = scale(vAt.xz, 1.62, .022) * .82; // the ring of angles
          wood = mix(wood, vec3(.90, .92, .91), mark * (.75 + .25 * n2(vAt.xz * 60.)));
          diffuseColor.rgb = mix(wood, vec3(.93), chalk); float open = touch(vAt);`)
        .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = roughness + .12 * n2(vAt.xz * vec2(13., 1.4)) + .1 * mark;')
        .replace('#include <lights_fragment_begin>', lights).replace('#include <lights_fragment_maps>', kept)
        .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= open; reflectedLight.indirectSpecular *= open * uAround; reflectedLight.directDiffuse *= mix(1., open, .55); reflectedLight.directSpecular *= open;')
        // Reflections come from the walls where they are, not from infinitely far away.
        .replace('#include <envmap_physical_pars_fragment>', ShaderChunk.envmap_physical_pars_fragment.replace('vec4 envMapColor = textureLod( envMap, envMapRotation * reflectVec, roughnessToMip( roughness ) );', /* glsl */`
          vec3 far = max((vec3(8., 6.6, 8.) - vAt) / reflectVec, (vec3(-8., 0., -8.) - vAt) / reflectVec); reflectVec = vAt + reflectVec * min(min(far.x, far.y), far.z) - vec3(0., 1.2, 0.);
          vec4 envMapColor = textureLod( envMap, reflectVec, roughnessToMip( roughness ) );`));
    });
  }

  show(side: 1 | -1 | 0, lit: number) { this.group.visible = side !== 0; if (side) this.own.uSide.value = side; this.own.uLit.value = lit; }
  tick() {}
}
