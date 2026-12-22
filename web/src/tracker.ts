// Starts the body tracker. The same code runs in the background worker and, where that isn't possible, on the page.
import { FilesetResolver, PoseLandmarker, type PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import type { Landmark } from './engine/geometry';

export type Chip = 'GPU' | 'CPU';
export interface Body { image: Landmark[]; world: Landmark[] }
export interface Finder { chip: Chip; find(shot: ImageBitmap | HTMLCanvasElement, at: number): Body | null }

/** `folder` is the full address of the tracker's files. */
export async function start(folder: string, chip?: Chip): Promise<Finder> {
  const off = typeof document === 'undefined', files = await FilesetResolver.forVisionTasks(folder, off); // a worker loads its engine as a module, a page with a script tag
  const make = (delegate: Chip) => PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: `${folder}/pose_landmarker_full.task`, delegate }, runningMode: 'VIDEO', numPoses: 1, ...(off && { canvas: new OffscreenCanvas(256, 256) }),
  });
  let used: Chip = chip ?? 'GPU';
  const pose = await make(used).catch(e => { if (used === 'CPU') throw e; used = 'CPU'; return make('CPU'); });
  // The first picture takes seconds longer than the rest, so get it over with now.
  const blank = off ? new OffscreenCanvas(256, 256) : Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
  (blank.getContext('2d') as CanvasRenderingContext2D).fillRect(0, 0, 256, 256);
  pose.detectForVideo(blank, performance.now());
  let last = performance.now();
  return { chip: used, find: (shot, at) => read(pose.detectForVideo(shot, (last = Math.max(last + 1, at))), shot.width, shot.height) };
}

function read(r: PoseLandmarkerResult, w: number, h: number): Body | null {
  const image = r.landmarks[0], world = r.worldLandmarks[0];
  return image && world ? {
    image: image.map(p => ({ x: p.x * w, y: p.y * h, z: p.z * w, visibility: p.visibility ?? 0 })),
    world: world.map(p => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility ?? 0 })),
  } : null;
}
