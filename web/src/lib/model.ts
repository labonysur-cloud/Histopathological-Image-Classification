import * as ort from 'onnxruntime-web/wasm';
import { CLASS_NAMES } from './data';
import { GradCamHeadWeights, parseGradCamHead } from './gradcam';

export interface LoadedModelBundle {
  session: ort.InferenceSession;
  head: GradCamHeadWeights;
  classNames: string[];
  modelFile: string;
  inputName: string;
  outputNames: {
    probs: string;
    convOut: string;
    hidden: string;
  };
}

export interface RawInferenceResult {
  probs: Float32Array;
  convOut: Float32Array;
  hidden: Float32Array;
  classNames: string[];
  inferenceMs: number;
}

export type ProgressCallback = (status: string, percent: number | null) => void;

const MODEL_BASE_URL = (
  import.meta.env.VITE_MODEL_BASE_URL || '/model'
).replace(/\/+$/, '');

// Configure ONNX Runtime Web WASM assets from jsDelivr CDN (keeps Cloudflare Pages bundle tiny)
ort.env.wasm.wasmPaths =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1; // Works cleanly with or without SharedArrayBuffer / COOP/COEP headers

async function fetchWithProgress(
  url: string,
  label: string,
  onProgress: ProgressCallback,
): Promise<ArrayBuffer> {
  // Use browser Cache API when available so repeat visits are instant
  const cacheName = 'histopathology-onnx-v1';
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached) {
        onProgress(`Loaded ${label} from browser cache`, 100);
        return await cached.arrayBuffer();
      }
    } catch {
      // Ignore cache API failures (e.g. private browsing restrictions)
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText})`);
  }

  const contentLength = Number(res.headers.get('Content-Length') || '0');
  if (!res.body || contentLength === 0) {
    onProgress(`Downloading ${label}...`, null);
    const buf = await res.arrayBuffer();
    return buf;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const pct = Math.min(99, Math.round((received / contentLength) * 100));
      const mbDone = (received / 1024 / 1024).toFixed(1);
      const mbTotal = (contentLength / 1024 / 1024).toFixed(1);
      onProgress(`Downloading ${label}: ${mbDone} / ${mbTotal} MB`, pct);
    }
  }

  const combined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  // Save in Cache API asynchronously
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(
        url,
        new Response(combined.slice().buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Best effort cache write
    }
  }

  return combined.buffer;
}

export async function loadOnnxModel(
  onProgress: ProgressCallback,
): Promise<LoadedModelBundle> {
  onProgress('Checking model metadata...', 2);

  let classNames = [...CLASS_NAMES];
  let modelFile = 'model_fp16.onnx';
  let headFile = 'gradcam_head.bin';
  let outputNames = {
    probs: 'predictions',
    convOut: 'resnet50',
    hidden: 'classifier_dense',
  };

  try {
    const metaRes = await fetch(`${MODEL_BASE_URL}/model_meta.json`);
    if (metaRes.ok) {
      const meta = await metaRes.json();
      if (Array.isArray(meta.class_names) && meta.class_names.length > 0) {
        classNames = meta.class_names;
      }
      if (meta.artifacts?.fp16?.file) {
        modelFile = meta.artifacts.fp16.file;
      } else if (meta.artifacts?.fp32?.file) {
        modelFile = meta.artifacts.fp32.file;
      }
      if (meta.gradcam_head?.file) {
        headFile = meta.gradcam_head.file;
      }
      if (meta.outputs?.probs?.name && meta.outputs?.conv_out?.name && meta.outputs?.hidden?.name) {
        outputNames = {
          probs: meta.outputs.probs.name,
          convOut: meta.outputs.conv_out.name,
          hidden: meta.outputs.hidden.name,
        };
      }
    }
  } catch {
    // Proceed with default file names
  }

  const [modelBuf, headBuf] = await Promise.all([
    fetchWithProgress(`${MODEL_BASE_URL}/${modelFile}`, modelFile, onProgress),
    fetchWithProgress(`${MODEL_BASE_URL}/${headFile}`, headFile, () => {}),
  ]);

  onProgress('Initializing ONNX Runtime Web session...', 100);
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  const head = parseGradCamHead(headBuf, 2048, 256, classNames.length);
  const inputName = session.inputNames[0] || 'image';

  onProgress('Ready for in-browser inference', 100);
  return { session, head, classNames, modelFile, inputName, outputNames };
}

/**
 * Extracts a [1, 224, 224, 3] float32 RGB tensor in [0, 255].
 * Preprocessing (BGR swap & ImageNet mean subtraction) is baked inside the ONNX graph.
 */
export function imageToTensor(img: HTMLImageElement): ort.Tensor {
  const size = 224;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const floatData = new Float32Array(size * size * 3);

  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    floatData[j] = data[i];         // R [0..255]
    floatData[j + 1] = data[i + 1]; // G [0..255]
    floatData[j + 2] = data[i + 2]; // B [0..255]
  }

  return new ort.Tensor('float32', floatData, [1, size, size, 3]);
}

export async function runInference(
  bundle: LoadedModelBundle,
  img: HTMLImageElement,
): Promise<RawInferenceResult> {
  const tensor = imageToTensor(img);
  const t0 = performance.now();
  const outputs = await bundle.session.run({ [bundle.inputName]: tensor });
  const inferenceMs = Math.round(performance.now() - t0);

  const probs = new Float32Array(outputs[bundle.outputNames.probs].data as Float32Array);
  const convOut = new Float32Array(outputs[bundle.outputNames.convOut].data as Float32Array);
  const hidden = new Float32Array(outputs[bundle.outputNames.hidden].data as Float32Array);

  return {
    probs,
    convOut,
    hidden,
    classNames: bundle.classNames,
    inferenceMs,
  };
}
