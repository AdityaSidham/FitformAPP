// The body tracker, in the background, so finding you in a picture never holds up the 3D scene.
import { reading, type Reading } from './light';
import { keepHome } from './private';
import { start, type Body, type Chip, type Finder } from './tracker';

export type Ask = { folder: string; chip?: Chip } | { shot: ImageBitmap; at: number; /** Send the cleaned picture too, if there is one. */ both: boolean };
export type Answer = { ready: Chip } | { failed: string } | { body: Body | null; shot: ImageBitmap; took: number; light: Reading; clean?: ImageBitmap };

const page = self as unknown as { onmessage: ((e: MessageEvent<Ask>) => void) | null; postMessage(m: Answer, hand?: Transferable[]): void };
let finder: Finder | null = null;
keepHome();
page.onmessage = async ({ data }) => {
  try {
    if ('folder' in data) { finder = await start(data.folder, data.chip); page.postMessage({ ready: finder.chip }); return; }
    const began = performance.now(), body = finder!.find(data.shot, data.at), took = performance.now() - began, clean = data.both ? (finder!.cleaned as OffscreenCanvas | null)?.transferToImageBitmap() : undefined;
    page.postMessage({ body, shot: data.shot, took, light: reading(finder!.light), clean }, clean ? [data.shot, clean] : [data.shot]); // the picture goes back to be drawn with its joints
  } catch (e) { page.postMessage({ failed: String(e) }); }
};
