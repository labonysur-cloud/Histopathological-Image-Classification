/**
 * Exact analytical Grad-CAM for ResNet50 with head:
 *   conv_out [7, 7, 2048] -> GAP [2048] -> Dense(256, relu) -> Dense(5, softmax)
 *
 * Mathematically identical to TensorFlow GradientTape Grad-CAM w.r.t.
 * `conv5_block3_out` for any target class index `c`.
 */

export interface GradCamHeadWeights {
  w1: Float32Array; // [2048, 256] row-major
  b1: Float32Array; // [256]
  w2: Float32Array; // [256, 5] row-major
  b2: Float32Array; // [5]
  inDim: number;    // 2048
  hiddenDim: number; // 256
  numClasses: number; // 5
}

export function parseGradCamHead(
  buffer: ArrayBuffer,
  inDim = 2048,
  hiddenDim = 256,
  numClasses = 5,
): GradCamHeadWeights {
  const full = new Float32Array(buffer);
  let offset = 0;

  const w1Len = inDim * hiddenDim;
  const w1 = full.subarray(offset, offset + w1Len);
  offset += w1Len;

  const b1 = full.subarray(offset, offset + hiddenDim);
  offset += hiddenDim;

  const w2Len = hiddenDim * numClasses;
  const w2 = full.subarray(offset, offset + w2Len);
  offset += w2Len;

  const b2 = full.subarray(offset, offset + numClasses);

  return { w1, b1, w2, b2, inDim, hiddenDim, numClasses };
}

/**
 * Computes a normalized (7 x 7) Grad-CAM heatmap in [0, 1].
 */
export function computeExactGradCam(
  convOut: Float32Array, // [H * W * C], NHWC = [7, 7, 2048]
  hidden: Float32Array,  // [256] post-ReLU
  probs: Float32Array,   // [5] softmax
  head: GradCamHeadWeights,
  targetClass: number,
  h = 7,
  w = 7,
): Float32Array {
  const C = head.inDim;
  const H = head.hiddenDim;
  const K = head.numClasses;
  const spatial = h * w;

  // d(p_c) / d(z_j) = p_c * (delta_{cj} - p_j)
  const pC = probs[targetClass];
  const dLogits = new Float32Array(K);
  for (let j = 0; j < K; j++) {
    dLogits[j] = pC * ((j === targetClass ? 1 : 0) - probs[j]);
  }

  // Backprop through Dense(5) + ReLU of Dense(256)
  const dHidden = new Float32Array(H);
  for (let u = 0; u < H; u++) {
    if (hidden[u] <= 0) continue; // ReLU gate
    let sum = 0;
    const row = u * K;
    for (let j = 0; j < K; j++) {
      sum += dLogits[j] * head.w2[row + j];
    }
    dHidden[u] = sum;
  }

  // Pooled gradient per conv channel k: (1 / 49) * sum_u dHidden[u] * W1[k, u]
  const weights = new Float32Array(C);
  const invSpatial = 1 / spatial;
  for (let k = 0; k < C; k++) {
    let sum = 0;
    const row = k * H;
    for (let u = 0; u < H; u++) {
      const dh = dHidden[u];
      if (dh !== 0) {
        sum += dh * head.w1[row + u];
      }
    }
    weights[k] = sum * invSpatial;
  }

  // Weighted sum over channels + ReLU + normalize
  const heatmap = new Float32Array(spatial);
  let maxVal = 0;
  for (let i = 0; i < spatial; i++) {
    const base = i * C;
    let sum = 0;
    for (let k = 0; k < C; k++) {
      sum += convOut[base + k] * weights[k];
    }
    const v = sum > 0 ? sum : 0;
    heatmap[i] = v;
    if (v > maxVal) maxVal = v;
  }

  const denom = maxVal > 1e-8 ? maxVal : 1;
  for (let i = 0; i < spatial; i++) {
    heatmap[i] /= denom;
  }
  return heatmap;
}

/**
 * Renders a bilinear-upscaled jet heatmap blended onto the source image canvas.
 */
export function renderGradCamOverlay(
  canvas: HTMLCanvasElement,
  sourceImage: HTMLImageElement | HTMLCanvasElement,
  heatmap: Float32Array,
  alpha = 0.45,
  gridSize = 7,
): void {
  const size = 448;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Draw crisp original image first
  ctx.drawImage(sourceImage, 0, 0, size, size);
  const baseData = ctx.getImageData(0, 0, size, size);
  const pixels = baseData.data;

  // Create tiny 7x7 heatmap canvas and let browser bilinear-upscale smoothly
  const hmCanvas = document.createElement('canvas');
  hmCanvas.width = gridSize;
  hmCanvas.height = gridSize;
  const hmCtx = hmCanvas.getContext('2d');
  if (!hmCtx) return;

  const hmImg = hmCtx.createImageData(gridSize, gridSize);
  for (let i = 0; i < gridSize * gridSize; i++) {
    const v = Math.max(0, Math.min(1, heatmap[i]));
    const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
    const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
    const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
    const idx = i * 4;
    hmImg.data[idx] = Math.round(r * 255);
    hmImg.data[idx + 1] = Math.round(g * 255);
    hmImg.data[idx + 2] = Math.round(b * 255);
    hmImg.data[idx + 3] = 255;
  }
  hmCtx.putImageData(hmImg, 0, 0);

  const upCanvas = document.createElement('canvas');
  upCanvas.width = size;
  upCanvas.height = size;
  const upCtx = upCanvas.getContext('2d');
  if (!upCtx) return;
  upCtx.imageSmoothingEnabled = true;
  upCtx.imageSmoothingQuality = 'high';
  upCtx.drawImage(hmCanvas, 0, 0, size, size);
  const upPixels = upCtx.getImageData(0, 0, size, size).data;

  const invAlpha = 1 - alpha;
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = Math.round(invAlpha * pixels[i] + alpha * upPixels[i]);
    pixels[i + 1] = Math.round(invAlpha * pixels[i + 1] + alpha * upPixels[i + 1]);
    pixels[i + 2] = Math.round(invAlpha * pixels[i + 2] + alpha * upPixels[i + 2]);
  }
  ctx.putImageData(baseData, 0, 0);
}
