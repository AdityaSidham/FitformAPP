// The hand tracker, in its own worker, so it can't slow the body tracker or the 3D scene.
import * as ort from 'onnxruntime-web/wasm';
import runtime from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { keepHome } from './private';

export type HandAsk = { folder: string } | { id: number; shot: ImageBitmap };
export type HandAnswer = { ready: true } | { failed: string } | { id: number; at: [number, number][]; sure: number[]; took: number };

const SIZE = 256, MEAN = [123.675, 116.28, 103.53], SPREAD = [58.395, 57.12, 57.375];
const page = self as unknown as { onmessage: ((e: MessageEvent<HandAsk>) => void) | null; postMessage(m: HandAnswer): void };
const paper = new OffscreenCanvas(SIZE, SIZE).getContext('2d', { willReadFrequently: true })!, input = new Float32Array(3 * SIZE * SIZE);
let net: ort.InferenceSession | null = null;
keepHome();

async function find(shot: ImageBitmap) {
  paper.fillStyle = '#000'; paper.fillRect(0, 0, SIZE, SIZE); paper.drawImage(shot, 0, 0, SIZE, SIZE); shot.close();
  const { data } = paper.getImageData(0, 0, SIZE, SIZE), many = SIZE * SIZE;
  for (let c = 0; c < 3; c++) for (let i = 0; i < many; i++) input[c * many + i] = (data[i * 4 + c] - MEAN[c]) / SPREAD[c];
  // The answer is one row per spot saying how likely each half pixel is, for x and for y.
  const out = await net!.run({ input: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) }), [xs, ys] = [out.simcc_x.data as Float32Array, out.simcc_y.data as Float32Array], long = SIZE * 2;
  const top = (v: Float32Array, k: number) => { let best = k * long; for (let i = best + 1; i < (k + 1) * long; i++) if (v[i] > v[best]) best = i; return [(best - k * long) / 2, v[best]] as const; };
  const spots = Array.from({ length: 21 }, (_, k) => [top(xs, k), top(ys, k)] as const);
  return { at: spots.map(([x, y]): [number, number] => [x[0], y[0]]), sure: spots.map(([x, y]) => Math.min(x[1], y[1])) };
}

page.onmessage = async ({ data }) => {
  try {
    if ('folder' in data) {
      ort.env.wasm.wasmPaths = { wasm: new URL(runtime, self.location.href).href }; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
      net = await ort.InferenceSession.create(`${data.folder}/hand.onnx`, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      page.postMessage({ ready: true }); return;
    }
    const began = performance.now(), found = await find(data.shot);
    page.postMessage({ id: data.id, ...found, took: performance.now() - began });
  } catch (e) { page.postMessage({ failed: String(e) }); }
};
