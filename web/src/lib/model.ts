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

export const DEFAULT_MODEL_BASE_URL =
  'https://huggingface.co/Labony/histopathology-resnet50-onnx/resolve/main';

const MODEL_BASE_URL = (
  import.meta.env.VITE_MODEL_BASE_URL || DEFAULT_MODEL_BASE_URL
).replace(/\/+$/, '');

// Keep single-threaded WASM so it runs cleanly without COOP/COEP headers on any host
ort.env.wasm.wasmPaths =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

const CACHE_NAME = 'histopathology-onnx-v1';

async function fetchWithProgress(
  url: string,
  label: string,
  onProgress: ProgressCallback,
): Promise<ArrayBuffer> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        onProgress(`Loaded ${label} from local browser cache`, 100);
        return await cached.arrayBuffer();
      }
    } catch {
      // Cache API may be unavailable in restricted browsing modes
    }
  }

  const res = await fetch(url, { referrerPolicy: 'no-referrer' });
  if (!res.ok) {
    throw new Error(`Could not fetch ${label} (HTTP ${res.status})`);
  }

  const contentLength = Number(res.headers.get('Content-Length') || '0');
  if (!res.body || contentLength === 0) {
    onProgress(`Downloading ${label}…`, null);
    return await res.arrayBuffer();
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
      onProgress(`Downloading model weights — ${mbDone} / ${mbTotal} MB`, pct);
    }
  }

  const combined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(combined.slice().buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Best-effort cache write
    }
  }

  return combined.buffer;
}

export async function loadOnnxModel(
  onProgress: ProgressCallback,
): Promise<LoadedModelBundle> {
  onProgress('Connecting to model repository…', 4);

  let classNames = [...CLASS_NAMES];
  let modelFile = 'model_fp16.onnx';
  let headFile = 'gradcam_head.bin';
  let outputNames = {
    probs: 'predictions',
    convOut: 'resnet50',
    hidden: 'classifier_dense',
  };

  try {
    const metaRes = await fetch(`${MODEL_BASE_URL}/model_meta.json`, {
      referrerPolicy: 'no-referrer',
    });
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
      if (
        meta.outputs?.probs?.name &&
        meta.outputs?.conv_out?.name &&
        meta.outputs?.hidden?.name
      ) {
        outputNames = {
          probs: meta.outputs.probs.name,
          convOut: meta.outputs.conv_out.name,
          hidden: meta.outputs.hidden.name,
        };
      }
    }
  } catch {
    // Fall back to canonical artifact names
  }

  const [modelBuf, headBuf] = await Promise.all([
    fetchWithProgress(`${MODEL_BASE_URL}/${modelFile}`, modelFile, onProgress),
    fetchWithProgress(`${MODEL_BASE_URL}/${headFile}`, headFile, () => {}),
  ]);

  onProgress('Preparing inference engine…', 100);
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  const head = parseGradCamHead(headBuf, 2048, 256, classNames.length);
  const inputName = session.inputNames[0] || 'image';

  onProgress('Model ready in browser', 100);
  return { session, head, classNames, modelFile, inputName, outputNames };
}

/**
 * Extracts a [1, 224, 224, 3] float32 RGB tensor in [0, 255].
 * ResNet50 Caffe preprocessing (RGB→BGR, mean subtraction) is baked inside the ONNX graph.
 */
export function imageToTensor(img: HTMLImageElement): ort.Tensor {
  const size = 224;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context is unavailable.');

  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const floatData = new Float32Array(size * size * 3);

  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    floatData[j] = data[i];
    floatData[j + 1] = data[i + 1];
    floatData[j + 2] = data[i + 2];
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

  const probs = new Float32Array(
    outputs[bundle.outputNames.probs].data as Float32Array,
  );
  const convOut = new Float32Array(
    outputs[bundle.outputNames.convOut].data as Float32Array,
  );
  const hidden = new Float32Array(
    outputs[bundle.outputNames.hidden].data as Float32Array,
  );

  return {
    probs,
    convOut,
    hidden,
    classNames: bundle.classNames,
    inferenceMs,
  };
}
