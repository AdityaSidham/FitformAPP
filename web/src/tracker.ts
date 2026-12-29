// Starts the body tracker. The same code runs in the background worker and, where that isn't possible, on the page.
import { FilesetResolver, PoseLandmarker, type PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import type { Landmark } from './engine/geometry';
import { Lens, type Reading } from './light';

export type Chip = 'GPU' | 'CPU';
export interface Body { image: Landmark[]; world: Landmark[] }
export interface Finder { chip: Chip; readonly light: Reading; /** The picture it really looked at, if the last one needed cleaning. */ readonly cleaned: HTMLCanvasElement | OffscreenCanvas | null; find(shot: ImageBitmap | HTMLCanvasElement, at: number): Body | null }

/** How sure it has to be to find somebody, in good light and in a grainy picture, which makes it less sure of everything. Asking for 0.7 there
 *  lost a third of the people. The person check is as strict in any light, and that's what keeps empty rooms out. To stay with somebody it needs
 *  0.5: at 0.7 it kept losing people. */
const FIND = { good: 0.7, grainy: 0.5 };

/** `folder` is the full address of the tracker's files. `find` and `clean` are there to measure what they're worth. */
export async function start(folder: string, chip?: Chip, { find, clean = true }: { find?: number; clean?: boolean } = {}): Promise<Finder> {
  const off = typeof document === 'undefined', files = await FilesetResolver.forVisionTasks(folder, off); // a worker loads its engine as a module, a page with a script tag
  let sure = find ?? FIND.good;
  const make = (delegate: Chip) => PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: `${folder}/pose_landmarker_full.task`, delegate }, runningMode: 'VIDEO', numPoses: 1, minPoseDetectionConfidence: sure, ...(off && { canvas: new OffscreenCanvas(256, 256) }),
  });
  let used: Chip = chip ?? 'GPU';
  const pose = await make(used).catch(e => { if (used === 'CPU') throw e; used = 'CPU'; return make('CPU'); });
  // The first picture takes seconds longer than the rest, so get it over with now.
  const blank = off ? new OffscreenCanvas(256, 256) : Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
  (blank.getContext('2d') as CanvasRenderingContext2D).fillRect(0, 0, 256, 256);
  pose.detectForVideo(blank, performance.now());
  let last = performance.now(); const lens = new Lens(), { light } = lens;
  return {
    chip: used, light, get cleaned() { return clean ? lens.cleaned : null; },
    find: (shot, at) => {
      const body = read(pose.detectForVideo(clean ? lens.through(shot, at) : shot, (last = Math.max(last + 1, at))), shot.width, shot.height), want = find ?? (light.cleaning ? FIND.grainy : FIND.good);
      if (!body && want !== sure) { sure = want; void pose.setOptions({ minPoseDetectionConfidence: want }); } // takes 12 ms, but forgets who it was following
      return body;
    },
  };
}

function read(r: PoseLandmarkerResult, w: number, h: number): Body | null {
  const image = r.landmarks[0], world = r.worldLandmarks[0];
  return image && world ? {
    image: image.map(p => ({ x: p.x * w, y: p.y * h, z: p.z * w, visibility: p.visibility ?? 0 })),
    world: world.map(p => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility ?? 0 })),
  } : null;
}
