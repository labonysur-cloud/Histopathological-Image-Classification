import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  ImagePlus,
  X,
} from 'lucide-react';
import {
  BENCHMARK_ROWS,
  CLASS_INFO,
  DATASET_URL,
  FIGURES,
  HF_MODEL_URL,
  ONNX_PARITY_ROWS,
  PER_CLASS_ROWS,
  REPO_URL,
  type FigureItem,
} from './lib/data';
import { computeExactGradCam, renderGradCamOverlay } from './lib/gradcam';
import {
  loadOnnxModel,
  runInference,
  type LoadedModelBundle,
  type RawInferenceResult,
} from './lib/model';

type Page = 'classify' | 'research';

function readPageFromHash(): Page {
  return window.location.hash === '#/research' ? 'research' : 'classify';
}

export default function App() {
  const [page, setPage] = useState<Page>(readPageFromHash);

  // Model state
  const [bundle, setBundle] = useState<LoadedModelBundle | null>(null);
  const [modelState, setModelState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [statusText, setStatusText] = useState('ResNet50 (FP16 ONNX, 46.9 MB) loads once into your browser.');
  const [progress, setProgress] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Specimen & inference state
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RawInferenceResult | null>(null);
  const [viewMode, setViewMode] = useState<'original' | 'heatmap'>('heatmap');
  const [targetClassIdx, setTargetClassIdx] = useState(0);
  const [alpha, setAlpha] = useState(0.45);

  // Research page state
  const [figFilter, setFigFilter] = useState<'All' | FigureItem['group']>('All');
  const [lightbox, setLightbox] = useState<FigureItem | null>(null);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onHash = () => setPage(readPageFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  function navigate(next: Page) {
    setPage(next);
    window.location.hash = next === 'research' ? '#/research' : '#/';
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function ensureModelLoaded(): Promise<LoadedModelBundle | null> {
    if (bundle) return bundle;
    if (modelState === 'loading') return null;
    setErrorMsg(null);
    setModelState('loading');
    try {
      const loaded = await loadOnnxModel((msg, pct) => {
        setStatusText(msg);
        setProgress(pct);
      });
      setBundle(loaded);
      setModelState('ready');
      setStatusText(`Model ready · ${loaded.modelFile} (runs locally in your browser)`);
      setProgress(100);
      return loaded;
    } catch (err) {
      setModelState('error');
      setStatusText('Could not load model weights.');
      setProgress(null);
      setErrorMsg(
        err instanceof Error
          ? `${err.message}. Check your internet connection or try again.`
          : 'Failed to load model.',
      );
      return null;
    }
  }

  function handleFile(file: File | null | undefined) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setErrorMsg('Please select a PNG, JPEG, or WebP histopathology image.');
      return;
    }
    setErrorMsg(null);
    setResult(null);
    setFileName(file.name);
    setViewMode('original');
    const url = URL.createObjectURL(file);
    setImageUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return url;
    });
  }

  async function handleAnalyze() {
    if (!imgRef.current) return;
    setErrorMsg(null);
    setRunning(true);
    try {
      const activeBundle = await ensureModelLoaded();
      if (!activeBundle) return;

      const img = imgRef.current;
      if (!img.complete) {
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error('Image failed to decode.'));
        });
      }

      const out = await runInference(activeBundle, img);
      setResult(out);
      let best = 0;
      for (let i = 1; i < out.probs.length; i++) {
        if (out.probs[i] > out.probs[best]) best = i;
      }
      setTargetClassIdx(best);
      setViewMode('heatmap');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Classification failed.');
    } finally {
      setRunning(false);
    }
  }

  // Render exact analytical Grad-CAM overlay whenever prediction / target class / opacity / page changes
  useEffect(() => {
    if (
      page !== 'classify' ||
      !result ||
      !bundle ||
      !imgRef.current ||
      !heatmapCanvasRef.current ||
      viewMode !== 'heatmap'
    ) {
      return;
    }

    const img = imgRef.current;
    const canvas = heatmapCanvasRef.current;
    const draw = () => {
      const hm = computeExactGradCam(
        result.convOut,
        result.hidden,
        result.probs,
        bundle.head,
        targetClassIdx,
        7,
        7,
      );
      renderGradCamOverlay(canvas, img, hm, alpha, 7);
    };

    if (img.complete && img.naturalWidth > 0) {
      draw();
      return;
    }

    img.addEventListener('load', draw, { once: true });
    return () => img.removeEventListener('load', draw);
  }, [page, result, bundle, targetClassIdx, alpha, viewMode]);

  const topPrediction = (() => {
    if (!result) return null;
    let best = 0;
    for (let i = 1; i < result.probs.length; i++) {
      if (result.probs[i] > result.probs[best]) best = i;
    }
    const id = result.classNames[best];
    return { id, prob: result.probs[best], meta: CLASS_INFO[id] };
  })();

  const visibleFigures =
    figFilter === 'All' ? FIGURES : FIGURES.filter((f) => f.group === figFilter);

  return (
    <div className="shell">
      <header className="header">
        <button className="wordmark" onClick={() => navigate('classify')}>
          <span className="wordmark-title">Histopathology</span>
          <span className="wordmark-sub">LC25000</span>
        </button>

        <nav className="nav" aria-label="Primary">
          <button
            className={`nav-link ${page === 'classify' ? 'active' : ''}`}
            onClick={() => navigate('classify')}
          >
            Classify
          </button>
          <button
            className={`nav-link ${page === 'research' ? 'active' : ''}`}
            onClick={() => navigate('research')}
          >
            Research
          </button>
          <a
            className="nav-ext"
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
          >
            GitHub <ArrowUpRight size={13} />
          </a>
        </nav>
      </header>

      {/* ================================================================
          PAGE 1 — MINIMAL USER CLASSIFIER
         ================================================================ */}
      {page === 'classify' && (
        <main>
          <section className="page-intro">
            <div className="eyebrow">In-browser tissue analysis</div>
            <h1 className="page-title">
              Lung &amp; colon histopathology classification
            </h1>
            <p className="page-lead">
              Upload a microscopy tile to classify it across five tissue types
              and inspect where the model looked using an exact Grad-CAM overlay.
              Your image stays on your device.
            </p>
          </section>

          <div className="workbench">
            {/* Left: Specimen Viewer */}
            <div className="specimen-card">
              <div className="specimen-bar">
                <span>
                  {fileName ? (
                    <strong>{fileName}</strong>
                  ) : (
                    'Specimen tile (224 × 224 RGB)'
                  )}
                </span>
                {result && (
                  <div className="view-switch" role="group" aria-label="Overlay toggle">
                    <button
                      aria-pressed={viewMode === 'original'}
                      className={viewMode === 'original' ? 'active' : ''}
                      onClick={() => setViewMode('original')}
                    >
                      Original
                    </button>
                    <button
                      aria-pressed={viewMode === 'heatmap'}
                      className={viewMode === 'heatmap' ? 'active' : ''}
                      onClick={() => setViewMode('heatmap')}
                    >
                      Grad-CAM
                    </button>
                  </div>
                )}
              </div>

              <div className="specimen-stage">
                {imageUrl ? (
                  <>
                    <img
                      ref={imgRef}
                      src={imageUrl}
                      alt="Uploaded histopathology tile"
                      style={{
                        display: result && viewMode === 'heatmap' ? 'none' : 'block',
                      }}
                    />
                    {result && viewMode === 'heatmap' && (
                      <canvas ref={heatmapCanvasRef} />
                    )}
                  </>
                ) : (
                  <div
                    className={`drop-empty ${isDragOver ? 'dragover' : ''}`}
                    onClick={() => fileInputRef.current?.click()}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragOver(true);
                    }}
                    onDragLeave={() => setIsDragOver(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragOver(false);
                      handleFile(e.dataTransfer.files?.[0]);
                    }}
                  >
                    <div className="drop-icon">
                      <ImagePlus size={20} strokeWidth={1.7} />
                    </div>
                    <h3>Add a tissue image</h3>
                    <p>Drop a PNG, JPEG, or WebP tile here, or click to browse your device.</p>
                  </div>
                )}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
              </div>

              <div className="specimen-foot">
                <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--muted)' }}>
                  {result ? `Inference: ${result.inferenceMs} ms` : 'Client-side WASM'}
                </span>
                {imageUrl && (
                  <div style={{ display: 'flex', gap: 14 }}>
                    <button
                      className="btn-link"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      Replace
                    </button>
                    <button
                      className="btn-link"
                      onClick={() => {
                        setImageUrl(null);
                        setFileName(null);
                        setResult(null);
                        setErrorMsg(null);
                      }}
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Right: Controls & Readout */}
            <div className="readout-col">
              <div className="model-line">
                <div className="model-line-top">
                  <span className="status-indicator">
                    <span className={`status-dot ${modelState}`} />
                    <span>{statusText}</span>
                  </span>
                  {modelState !== 'ready' && modelState !== 'loading' && (
                    <button className="btn-link" onClick={ensureModelLoaded}>
                      Preload
                    </button>
                  )}
                </div>
                {modelState === 'loading' && progress !== null && (
                  <div className="thin-bar">
                    <div
                      className="thin-bar-fill"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                )}
              </div>

              <div className="btn-row">
                <button
                  className={result ? 'btn btn-quiet' : 'btn btn-primary'}
                  style={result ? { flex: 1 } : undefined}
                  disabled={!imageUrl || running || modelState === 'loading'}
                  onClick={handleAnalyze}
                >
                  {modelState === 'loading'
                    ? 'Downloading model…'
                    : running
                      ? 'Analyzing tile…'
                      : result
                        ? 'Re-analyze tissue'
                        : 'Analyze tissue'}
                </button>
                {!imageUrl && (
                  <button
                    className="btn btn-quiet"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Choose image
                  </button>
                )}
              </div>

              {errorMsg && <div className="error-note">{errorMsg}</div>}

              {result && topPrediction ? (
                <div className="result-card">
                  <span
                    className={`result-tag ${
                      topPrediction.meta?.category === 'Benign' ? 'benign' : 'malignant'
                    }`}
                  >
                    {topPrediction.meta?.organ} · {topPrediction.meta?.category}
                  </span>

                  <div className="result-heading">
                    <h3>{topPrediction.meta?.label ?? topPrediction.id}</h3>
                    <span className="result-conf">
                      {(topPrediction.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="result-desc">{topPrediction.meta?.description}</p>

                  <div className="prob-list">
                    {result.classNames
                      .map((name, i) => ({ name, prob: result.probs[i] }))
                      .sort((a, b) => b.prob - a.prob)
                      .map((item) => {
                        const meta = CLASS_INFO[item.name];
                        return (
                          <div className="prob-item" key={item.name}>
                            <span className="mono">{item.name}</span>
                            <div className="prob-track">
                              <div
                                className="prob-fill"
                                style={{
                                  width: `${Math.max(1, item.prob * 100)}%`,
                                  background: meta?.color ?? 'var(--plum)',
                                }}
                              />
                            </div>
                            <span className="prob-val">
                              {(item.prob * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                  </div>

                  <div
                    className={`cam-controls ${viewMode !== 'heatmap' ? 'inactive' : ''}`}
                    title={
                      viewMode !== 'heatmap'
                        ? 'Switch to Grad-CAM view to adjust heatmap settings'
                        : undefined
                    }
                  >
                    <label>
                      Heatmap class
                      <select
                        disabled={viewMode !== 'heatmap'}
                        value={targetClassIdx}
                        onChange={(e) => {
                          setTargetClassIdx(Number(e.target.value));
                          setViewMode('heatmap');
                        }}
                      >
                        {result.classNames.map((name, i) => (
                          <option key={name} value={i}>
                            {name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label>
                      Opacity {Math.round(alpha * 100)}%
                      <input
                        type="range"
                        disabled={viewMode !== 'heatmap'}
                        min={0.15}
                        max={0.85}
                        step={0.05}
                        value={alpha}
                        onChange={(e) => setAlpha(Number(e.target.value))}
                      />
                    </label>
                  </div>
                </div>
              ) : (
                <div className="result-placeholder">
                  <strong>What this model runs:</strong> Fine-tuned ResNet50 trained
                  on the LC25000 dataset (<strong>97.65%</strong> test accuracy on
                  3,573 held-out tiles with zero source-tile leakage). It distinguishes{' '}
                  <span className="mono">colon_aca</span>,{' '}
                  <span className="mono">colon_n</span>,{' '}
                  <span className="mono">lung_aca</span>,{' '}
                  <span className="mono">lung_n</span>, and{' '}
                  <span className="mono">lung_scc</span>.
                  <br />
                  <br />
                  Want the full methodology, architecture diagram, and benchmarks?{' '}
                  <button
                    className="btn-link"
                    onClick={() => navigate('research')}
                  >
                    Read the Research page
                  </button>
                  .
                </div>
              )}
            </div>
          </div>

          <div className="disclaimer-line">
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              <strong>Research &amp; educational prototype only.</strong> This tool
              is trained solely on LC25000 benchmark images and is not a certified
              medical device. Do not use it for clinical diagnosis or treatment
              decisions.
            </span>
          </div>
        </main>
      )}

      {/* ================================================================
          PAGE 2 — RESEARCH, HONEST FINDINGS & ARCHITECTURE
         ================================================================ */}
      {page === 'research' && (
        <main>
          <section className="page-intro">
            <div className="eyebrow">Methodology &amp; evaluation</div>
            <h1 className="page-title">
              Research notes &amp; system architecture
            </h1>
            <p className="page-lead">
              A transparent summary of the LC25000 dataset split, five-backbone
              benchmark, preprocessing ablation, honest error profile, and the
              zero-cost browser inference stack powering this site.
            </p>
          </section>

          {/* 01 Overview & Honest Limitations */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">01</span>
              <div>
                <h2>Scope &amp; honest limitations</h2>
                <p>
                  Every metric reported here comes from an untouched test split.
                  A few important caveats are worth stating plainly up front.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="two-col-notes">
                <div className="note-box">
                  <h3>Single model vs. ensemble</h3>
                  <p>
                    The strongest reported result is the 5-model RGB soft-voting
                    ensemble (<strong>97.82%</strong>, 78 errors). To keep the
                    browser download practical, the live classifier runs the best
                    single model — fine-tuned <strong>ResNet50</strong> (
                    <strong>97.65%</strong>, 84 errors, 46.90 MB in FP16).
                  </p>
                </div>
                <div className="note-box">
                  <h3>Where errors still happen</h3>
                  <p>
                    Colon and benign lung classes reach ~99–100% F1. Nearly all
                    remaining mistakes occur between{' '}
                    <span className="mono">lung_aca</span> and{' '}
                    <span className="mono">lung_scc</span>, where glandular and
                    squamous morphology overlap visually.
                  </p>
                </div>
                <div className="note-box">
                  <h3>Otsu preprocessing ablation</h3>
                  <p>
                    CLAHE + Otsu binarization processed 25,000 / 25,000 tiles with
                    0 failures, yet EfficientNetB0 dropped from{' '}
                    <strong>96.95%</strong> (RGB) to <strong>85.45%</strong>{' '}
                    (Otsu). H&amp;E color staining carries essential diagnostic
                    signal.
                  </p>
                </div>
                <div className="note-box">
                  <h3>External generalization</h3>
                  <p>
                    LC25000 contains augmented 224×224 tiles derived from a single
                    source distribution. Real hospital whole-slide images vary in
                    scanner, magnification, and stain protocol — clinical use
                    requires independent multi-center validation.
                  </p>
                </div>
              </div>
            </div>
          </section>

          {/* 02 Dataset & Leakage-Controlled Split */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">02</span>
              <div>
                <h2>Dataset &amp; leakage-controlled split</h2>
                <p>
                  Because LC25000 contains multiple augmented copies of each
                  original tile, a random split leaks near-duplicates into test.
                  Grouping by source tile (<span className="mono">source_tile_group_70_15_15</span>)
                  prevents any cross-split leakage.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="split-bar" aria-label="Train Validation Test split proportions">
                <div className="split-train" title="Train: 17,606" />
                <div className="split-val" title="Validation: 3,821" />
                <div className="split-test" title="Test: 3,573" />
              </div>
              <div className="split-legend">
                <span>
                  <i className="swatch" style={{ background: 'var(--plum)' }} />
                  Train: <strong className="mono">17,606</strong> (70.4%)
                </span>
                <span>
                  <i className="swatch" style={{ background: '#7b7399' }} />
                  Validation: <strong className="mono">3,821</strong> (15.3%)
                </span>
                <span>
                  <i className="swatch" style={{ background: 'var(--sage)' }} />
                  Test (untouched): <strong className="mono">3,573</strong> (14.3%)
                </span>
              </div>
              <p style={{ marginTop: 14, fontSize: '0.86rem', color: 'var(--muted)' }}>
                Source:{' '}
                <a href={DATASET_URL} target="_blank" rel="noreferrer">
                  AndrewMVD LC25000 on Kaggle
                </a>{' '}
                · 25,000 balanced images (5,000 per class) · Trained with
                TensorFlow 2.21.0, 2× GPU (<span className="mono">mixed_float16</span>),
                batch size 16, dropout 0.35, label smoothing 0.05.
              </p>
            </div>
          </section>

          {/* 03 Model Benchmarks */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">03</span>
              <div>
                <h2>Benchmark results (untouched test split)</h2>
                <p>
                  Comparison of five ImageNet-pretrained backbones under frozen
                  and fine-tuned regimes, alongside the Otsu ablation and 5-model
                  soft-voting ensemble.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="table-wrap" style={{ marginBottom: 24 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Mode</th>
                      <th>Stage</th>
                      <th>Test Acc</th>
                      <th>Macro F1</th>
                      <th>Val Loss</th>
                      <th>Val Acc</th>
                      <th>Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {BENCHMARK_ROWS.map((row) => (
                      <tr
                        key={`${row.model}-${row.mode}-${row.stage}`}
                        className={row.emphasis ? 'emphasis' : ''}
                      >
                        <td>{row.model}</td>
                        <td className="mono">{row.mode}</td>
                        <td>{row.stage}</td>
                        <td className="mono">{(row.testAcc * 100).toFixed(2)}%</td>
                        <td className="mono">{row.macroF1.toFixed(4)}</td>
                        <td className="mono">
                          {row.valLoss !== null ? row.valLoss.toFixed(4) : '—'}
                        </td>
                        <td className="mono">
                          {row.valAcc !== null
                            ? `${(row.valAcc * 100).toFixed(2)}%`
                            : '—'}
                        </td>
                        <td style={{ color: 'var(--muted)' }}>{row.note ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Category</th>
                      <th>Support</th>
                      <th>ResNet50 Prec</th>
                      <th>ResNet50 Rec</th>
                      <th>ResNet50 F1</th>
                      <th>Ensemble F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {PER_CLASS_ROWS.map((row) => (
                      <tr key={row.classId}>
                        <td className="mono">{row.classId}</td>
                        <td>{CLASS_INFO[row.classId]?.category}</td>
                        <td className="mono">{row.support}</td>
                        <td className="mono">{row.resnetPrecision.toFixed(4)}</td>
                        <td className="mono">{row.resnetRecall.toFixed(4)}</td>
                        <td className="mono">{row.resnetF1.toFixed(4)}</td>
                        <td className="mono">{row.ensembleF1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* 04 System Architecture */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">04</span>
              <div>
                <h2>Zero-cost deployment architecture</h2>
                <p>
                  Because Hugging Face deprecated native Streamlit Spaces and
                  requires PRO ($9/month) for new Docker/CPU Spaces, inference
                  runs directly in the visitor&apos;s browser at $0/month with no
                  sleep timeout.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="arch-flow">
                <div className="arch-step">
                  <span className="arch-step-kicker">Step 01 · Training</span>
                  <h4>Kaggle 2× GPU</h4>
                  <p>
                    Trains 5 CNN backbones on the leakage-controlled LC25000
                    split and saves fine-tuned ResNet50 (<span className="mono">219.25 MB</span>).
                  </p>
                </div>
                <div className="arch-step">
                  <span className="arch-step-kicker">Step 02 · Export</span>
                  <h4>ONNX FP16 + Head</h4>
                  <p>
                    Strips augmentation/dropout, bakes ResNet50 preprocessing
                    into the graph, and exports <span className="mono">gradcam_head.bin</span>.
                  </p>
                </div>
                <div className="arch-step">
                  <span className="arch-step-kicker">Step 03 · Hosting</span>
                  <h4>HF Hub + Cloudflare</h4>
                  <p>
                    Public weights sit on Hugging Face Model Hub; static React
                    assets deploy globally on Cloudflare Workers.
                  </p>
                </div>
                <div className="arch-step">
                  <span className="arch-step-kicker">Step 04 · Inference</span>
                  <h4>Browser WASM</h4>
                  <p>
                    ONNX Runtime Web executes locally, caches weights once, and
                    computes exact analytical Grad-CAM in TypeScript.
                  </p>
                </div>
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Artifact</th>
                      <th>Size</th>
                      <th>Max |Diff| vs Keras</th>
                      <th>Role</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ONNX_PARITY_ROWS.map((item) => (
                      <tr key={item.artifact}>
                        <td className="mono">{item.artifact}</td>
                        <td className="mono">{item.size}</td>
                        <td className="mono">{item.maxDiff}</td>
                        <td>{item.role}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* 05 Figures & Evidence */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">05</span>
              <div>
                <h2>Figures &amp; Grad-CAM evidence</h2>
                <p>
                  Authentic plots exported directly from the Kaggle evaluation
                  archive. Click any figure to inspect it at full size.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="filter-bar">
                {(['All', 'Confusion Matrix', 'Training Curves', 'Grad-CAM'] as const).map(
                  (group) => (
                    <button
                      key={group}
                      className={`filter-btn ${figFilter === group ? 'active' : ''}`}
                      onClick={() => setFigFilter(group)}
                    >
                      {group}
                    </button>
                  ),
                )}
              </div>

              <div className="figure-grid">
                {visibleFigures.map((fig) => (
                  <figure
                    className="figure-card"
                    key={fig.id}
                    onClick={() => setLightbox(fig)}
                  >
                    <img src={fig.src} alt={fig.title} loading="lazy" />
                    <figcaption>
                      <h4>{fig.title}</h4>
                      <p>{fig.caption}</p>
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          </section>

          {/* 06 Reproducibility */}
          <section className="research-section">
            <div className="section-head">
              <span className="section-num">06</span>
              <div>
                <h2>Reproducibility &amp; links</h2>
                <p>
                  Source code, Kaggle notebook, exported metrics, and public
                  ONNX artifacts are all openly linked below.
                </p>
              </div>
            </div>
            <div className="section-body">
              <div className="note-box">
                <ul>
                  <li>
                    <strong>Source code &amp; notebook:</strong>{' '}
                    <a href={REPO_URL} target="_blank" rel="noreferrer">
                      github.com/labonysur-cloud/Histopathological-Image-Classification
                    </a>
                  </li>
                  <li>
                    <strong>Public ONNX model &amp; Grad-CAM head:</strong>{' '}
                    <a href={HF_MODEL_URL} target="_blank" rel="noreferrer">
                      huggingface.co/Labony/histopathology-resnet50-onnx
                    </a>
                  </li>
                  <li>
                    <strong>Benchmark dataset:</strong>{' '}
                    <a href={DATASET_URL} target="_blank" rel="noreferrer">
                      LC25000 Lung &amp; Colon Cancer Histopathological Images
                    </a>
                  </li>
                </ul>
              </div>
            </div>
          </section>
        </main>
      )}

      {lightbox && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          onClick={() => setLightbox(null)}
        >
          <div className="lightbox-inner" onClick={(e) => e.stopPropagation()}>
            <div className="lightbox-head">
              <strong>{lightbox.title}</strong>
              <button
                className="btn-quiet btn"
                style={{ padding: '4px 8px' }}
                onClick={() => setLightbox(null)}
                aria-label="Close figure"
              >
                <X size={16} />
              </button>
            </div>
            <img src={lightbox.src} alt={lightbox.title} />
            <div className="lightbox-cap">{lightbox.caption}</div>
          </div>
        </div>
      )}

      <footer className="footer">
        <span>Histopathological Image Classification · LC25000</span>
        <div className="footer-links">
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            GitHub
          </a>
          <a href={HF_MODEL_URL} target="_blank" rel="noreferrer">
            Hugging Face
          </a>
          <a href={DATASET_URL} target="_blank" rel="noreferrer">
            Dataset
          </a>
        </div>
      </footer>
    </div>
  );
}
