// Finds the body in each camera frame. The video is processed here in the browser and goes nowhere else.
import type { PoseLandmarker } from '@mediapipe/tasks-vision';
import type { Frame } from './engine/geometry';

let landmarker: Promise<PoseLandmarker> | null = null;

export function loadPose(): Promise<PoseLandmarker> {
  return (landmarker ??= (async () => {
    const { FilesetResolver, PoseLandmarker } = await import('@mediapipe/tasks-vision');
    const files = await FilesetResolver.forVisionTasks(`${import.meta.env.BASE_URL}pose`);
    const make = (delegate: 'GPU' | 'CPU') => PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: `${import.meta.env.BASE_URL}pose/pose_landmarker_full.task`, delegate }, runningMode: 'VIDEO', numPoses: 1,
    });
    const pose = await make('GPU').catch(() => make('CPU'));
    // The first picture takes seconds longer than the rest, so get it over with on the loading screen.
    const blank = Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
    blank.getContext('2d')!.fillRect(0, 0, 256, 256);
    pose.detectForVideo(blank, performance.now());
    return pose;
  })().catch(e => { landmarker = null; throw e; }));
}

export class CameraError extends Error {}

export async function openCamera(video: HTMLVideoElement): Promise<void> {
  if (!navigator.mediaDevices?.getUserMedia) throw new CameraError('This browser can only use the camera on a secure (https) page.');
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  } catch (e) {
    const name = (e as DOMException).name;
    throw new CameraError(
      name === 'NotAllowedError' ? 'Camera access is blocked. Allow it from the icon next to the address, then start again.'
      : name === 'NotFoundError' ? 'No camera found. Plug one in, or watch the demo instead.'
      : name === 'NotReadableError' ? 'Another app is using the camera. Close it, then start again.'
      : 'The camera did not start. Reload the page and try again.');
  }
  await video.play();
}

export function closeCamera(video: HTMLVideoElement) {
  (video.srcObject as MediaStream | null)?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
}

/** Calls back with a pose for each new video frame until the returned function is called. `shot` is the picture the pose belongs to. */
export function watch(video: HTMLVideoElement, pose: PoseLandmarker, each: (f: Frame | null, now: number, shot: HTMLCanvasElement) => void): () => void {
  const shot = document.createElement('canvas'), ctx = shot.getContext('2d')!;
  let on = true, last = -1;
  const next = () => ('requestVideoFrameCallback' in video ? video.requestVideoFrameCallback(look) : requestAnimationFrame(look));
  const look = () => {
    if (!on) return;
    const now = performance.now();
    if (video.videoWidth && now > last) {
      last = now;
      if (shot.width !== video.videoWidth || shot.height !== video.videoHeight) { shot.width = video.videoWidth; shot.height = video.videoHeight; }
      ctx.drawImage(video, 0, 0);
      const r = pose.detectForVideo(shot, now), image = r.landmarks[0], world = r.worldLandmarks[0], w = video.videoWidth, h = video.videoHeight;
      each(image && world ? {
        t: now / 1000,
        image: image.map(p => ({ x: p.x * w, y: p.y * h, z: p.z * w, visibility: p.visibility ?? 0 })),
        world: world.map(p => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility ?? 0 })),
      } : null, now, shot);
    }
    next();
  };
  next();
  return () => { on = false; };
}
