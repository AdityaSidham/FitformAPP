// The count in a video: a number as tall as a person, standing right behind the athlete. Going down presses it flat, like the big number on the screen.
import { CanvasTexture, LinearFilter, Mesh, MeshBasicMaterial, PlaneGeometry, SRGBColorSpace } from 'three';

/** How far behind the athlete it stands, in metres, and how sharp it is. */
const BEHIND = 1.15, SIZE = 1024;
/** Longer numbers get narrower letters, so they stay just as tall. */
const SHAPES = ['semi-expanded', 'condensed', 'extra-condensed'];

export class Digits {
  readonly mesh: Mesh<PlaneGeometry, MeshBasicMaterial>;
  private x = Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE }).getContext('2d')!;
  private picture = new CanvasTexture(this.x.canvas); private said = ''; private wide = 1;
  /** `size` is in metres: how tall it is, and how wide it may get. */
  constructor(private ink: string, private font: string, private size: { tall: number; wide: number }) {
    const stands = new PlaneGeometry(1, 1).translate(0, 0.5, 0); this.picture.colorSpace = SRGBColorSpace; this.picture.minFilter = LinearFilter; this.picture.generateMipmaps = false;
    this.mesh = new Mesh(stands, new MeshBasicMaterial({ map: this.picture, transparent: true, depthWrite: false, toneMapped: false })); this.mesh.name = 'count';
  }
  write(text: string) {
    if (text === this.said) return; this.said = text; const { x } = this;
    x.clearRect(0, 0, SIZE, SIZE); x.fillStyle = this.ink; x.font = `900 ${SHAPES[Math.min(SHAPES.length, text.length) - 1]} 1000px ${this.font}`;
    const m = x.measureText(text), w = m.actualBoundingBoxLeft + m.actualBoundingBoxRight, h = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent;
    x.save(); x.scale(SIZE / w, SIZE / h); x.fillText(text, m.actualBoundingBoxLeft, m.actualBoundingBoxAscent); x.restore(); // it fills the whole sheet, which gives it its shape back
    this.wide = Math.min(this.size.wide, (this.size.tall * w) / h); this.picture.needsUpdate = true;
  }
  /** Stands it behind the athlete, who's at `at`, for somebody who looks from `turn` degrees around them. `squash` presses it flat, and is 1 at the bottom of a rep. */
  stand(at: { x: number; z: number }, turn: number, squash: number) {
    const a = (turn * Math.PI) / 180, { position, rotation, scale } = this.mesh; position.set(at.x - Math.sin(a) * BEHIND, 0.01, at.z - Math.cos(a) * BEHIND); rotation.y = a;
    scale.set(this.wide * (1 + 0.08 * squash), this.size.tall * (1 - 0.42 * squash), 1);
  }
  dispose() { this.mesh.removeFromParent(); this.mesh.geometry.dispose(); this.mesh.material.dispose(); this.picture.dispose(); }
}
