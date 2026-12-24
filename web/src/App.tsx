import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  ExternalLink,
  Image as ImageIcon,
  Layers,
  Microscope,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  BENCHMARK_ROWS,
  CLASS_INFO,
  FIGURES,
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

type Tab = 'predict' | 'benchmarks' | 'figures' | 'methodology';

export default function App() {
  const [tab, setTab] = useState<Tab>('predict');
  const [figFilter, setFigFilter] = useState<'All' | FigureItem['group']>('All');

  // ONNX model state
  const [bundle, setBundle] = useState<LoadedModelBundle | null>(null);
  const [modelState, setModelState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [statusText, setStatusText] = useState('Click "Load AI Model" to run fine-tuned ResNet50 locally in your browser.');
  const [progress, setProgress] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Image + inference state
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RawInferenceResult | null>(null);
  const [targetClassIdx, setTargetClassIdx] = useState<number>(0);
  const [alpha, setAlpha] = useState<number>(0.48);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const gradcamCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  async function handleLoadModel() {
    if (modelState === 'loading' || modelState === 'ready') return;
    setErrorMsg(null);
    setModelState('loading');
    try {
      const loaded = await loadOnnxModel((msg, pct) => {
        setStatusText(msg);
        setProgress(pct);
      });
      setBundle(loaded);
      setModelState('ready');
      setStatusText(`Ready · ${loaded.modelFile} (running 100% locally in your browser)`);
      setProgress(100);
    } catch (err) {
      setModelState('error');
      setErrorMsg(
        err instanceof Error
          ? `${err.message}. Make sure VITE_MODEL_BASE_URL points to your Hugging Face Model Repo (or local /model/ files).`
          : 'Failed to load ONNX model.',
      );
      setStatusText('Model unavailable — check configuration.');
      setProgress(null);
    }
  }

  function handleFile(file: File | null | undefined) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setErrorMsg('Please upload a valid PNG, JPEG, or WebP histopathology image.');
      return;
    }
    setErrorMsg(null);
    setResult(null);
    setFileName(file.name);
    const url = URL.createObjectURL(file);
    setImageUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return url;
    });
  }

  async function handlePredict() {
    if (!bundle || !imgRef.current) return;
    setRunning(true);
    setErrorMsg(null);
    try {
      const out = await runInference(bundle, imgRef.current);
      setResult(out);
      let topIdx = 0;
      for (let i = 1; i < out.probs.length; i++) {
        if (out.probs[i] > out.probs[topIdx]) topIdx = i;
      }
      setTargetClassIdx(topIdx);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Inference failed.');
    } finally {
      setRunning(false);
    }
  }

  // Re-render exact Grad-CAM overlay whenever prediction, target class, or alpha changes
  useEffect(() => {
    if (!result || !bundle || !imgRef.current || !gradcamCanvasRef.current) return;
    const hm = computeExactGradCam(
      result.convOut,
      result.hidden,
      result.probs,
      bundle.head,
      targetClassIdx,
      7,
      7,
    );
    renderGradCamOverlay(gradcamCanvasRef.current, imgRef.current, hm, alpha, 7);
  }, [result, bundle, targetClassIdx, alpha]);

  const topPred = (() => {
    if (!result) return null;
    let best = 0;
    for (let i = 1; i < result.probs.length; i++) {
      if (result.probs[i] > result.probs[best]) best = i;
    }
    const id = result.classNames[best];
    return {
      index: best,
      id,
      prob: result.probs[best],
      meta: CLASS_INFO[id],
    };
  })();

  const filteredFigures =
    figFilter === 'All' ? FIGURES : FIGURES.filter((f) => f.group === figFilter);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Microscope size={20} />
          </div>
          <div>
            <h1>Histopathology Classifier</h1>
            <p>LC25000 · Fine-tuned ResNet50 · ONNX Runtime Web</p>
          </div>
        </div>
        <div className="top-links">
          <a className="pill-link" href={REPO_URL} target="_blank" rel="noreferrer">
            GitHub Repository <ExternalLink size={14} />
          </a>
        </div>
      </header>

      <div className="disclaimer">
        <AlertTriangle size={16} style={{ flexShrink: 0 }} />
        <span>
          <strong>Research &amp; Educational Prototype:</strong> Built on the LC25000 dataset.
          Not a certified medical device and not intended for clinical diagnosis.
        </span>
      </div>

      <section className="hero">
        <div className="badge-row">
          <span className="badge">
            <ShieldCheck size={13} /> Zero Server · 100% Client-Side Privacy
          </span>
          <span className="badge blue">
            <Cpu size={13} /> ONNX Runtime Web + Exact Grad-CAM
          </span>
        </div>
        <h2>Lung &amp; Colon Cancer Histopathology Classification</h2>
        <p className="hero-sub">
          Evaluated under a strict leakage-controlled source-tile group split (
          <span className="mono">source_tile_group_70_15_15</span>). Images never leave your
          device — the fine-tuned ResNet50 model executes directly inside your browser via
          WebAssembly, paired with exact analytical Grad-CAM heatmaps.
        </p>

        <div className="kpi-grid">
          <div className="kpi">
            <div className="kpi-label">Ensemble Test Acc</div>
            <div className="kpi-val">97.82%</div>
            <div className="kpi-sub">5-model RGB soft-voting</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Live Web Model</div>
            <div className="kpi-val">97.65%</div>
            <div className="kpi-sub">Fine-tuned ResNet50 (F1 0.9766)</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Untouched Test Set</div>
            <div className="kpi-val">3,573</div>
            <div className="kpi-sub">0 cross-split source leakage</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Inference Host</div>
            <div className="kpi-val">Browser</div>
            <div className="kpi-sub">$0/mo · no cold sleep</div>
          </div>
        </div>
      </section>

      <nav className="tabs" role="tablist">
        <button
          className={`tab-btn ${tab === 'predict' ? 'active' : ''}`}
          onClick={() => setTab('predict')}
        >
          <Sparkles size={15} /> Live AI Predictor
        </button>
        <button
          className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`}
          onClick={() => setTab('benchmarks')}
        >
          <BarChart3 size={15} /> Benchmarks &amp; Per-Class
        </button>
        <button
          className={`tab-btn ${tab === 'figures' ? 'active' : ''}`}
          onClick={() => setTab('figures')}
        >
          <ImageIcon size={15} /> Figures &amp; Grad-CAM Gallery
        </button>
        <button
          className={`tab-btn ${tab === 'methodology' ? 'active' : ''}`}
          onClick={() => setTab('methodology')}
        >
          <Layers size={15} /> Architecture &amp; Split
        </button>
      </nav>

      {tab === 'predict' && (
        <section className="panel">
          <h3 className="panel-title">In-Browser Inference &amp; Exact Grad-CAM</h3>
          <p className="panel-desc">
            The model is downloaded once (cached in your browser) from Hugging Face Model Hub
            and runs privately on your CPU using ONNX Runtime Web.
          </p>

          <div className="status-bar">
            <div className="status-info">
              <div className="status-label">
                <span className={`dot ${modelState}`} />
                <span>{statusText}</span>
              </div>
              {progress !== null && modelState === 'loading' && (
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${progress}%` }} />
                </div>
              )}
            </div>
            <button
              className="btn btn-primary"
              onClick={handleLoadModel}
              disabled={modelState === 'loading' || modelState === 'ready'}
            >
              <Cpu size={16} />
              {modelState === 'ready'
                ? 'Model Loaded'
                : modelState === 'loading'
                  ? 'Loading...'
                  : 'Load AI Model'}
            </button>
          </div>

          <div
            className={`dropzone ${isDragOver ? 'dragover' : ''}`}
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
            <Upload size={28} color="#2dd4bf" style={{ margin: '0 auto' }} />
            <strong>
              {fileName ? `Selected: ${fileName}` : 'Drop a histopathology tile here or click to browse'}
            </strong>
            <span>PNG, JPG, or WebP · Automatically resized to 224 × 224 RGB in browser</span>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
          </div>

          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              className="btn btn-primary"
              disabled={!bundle || !imageUrl || running}
              onClick={handlePredict}
            >
              <Activity size={16} />
              {running ? 'Running ResNet50...' : 'Run Prediction + Grad-CAM'}
            </button>
            {imageUrl && (
              <button
                className="btn btn-secondary"
                onClick={() => {
                  setImageUrl(null);
                  setFileName(null);
                  setResult(null);
                }}
              >
                Clear Image
              </button>
            )}
          </div>

          {errorMsg && <div className="error-box">{errorMsg}</div>}

          {imageUrl && (
            <>
              <div className="inference-grid">
                <div className="image-card">
                  <div className="image-card-head">
                    <span>Input Histopathology Tile</span>
                    <span className="mono" style={{ color: 'var(--muted)' }}>
                      224 × 224 RGB
                    </span>
                  </div>
                  <img ref={imgRef} src={imageUrl} alt="Uploaded histopathology tile" />
                </div>

                <div className="image-card">
                  <div className="image-card-head">
                    <span>Exact Grad-CAM Overlay</span>
                    <span className="mono" style={{ color: 'var(--accent)' }}>
                      {result ? result.classNames[targetClassIdx] : 'awaiting run'}
                    </span>
                  </div>
                  {result ? (
                    <canvas ref={gradcamCanvasRef} />
                  ) : (
                    <div
                      style={{
                        aspectRatio: '1 / 1',
                        display: 'grid',
                        placeItems: 'center',
                        color: 'var(--dim)',
                        fontSize: '0.86rem',
                        padding: 20,
                        textAlign: 'center',
                      }}
                    >
                      Load the model and click &ldquo;Run Prediction + Grad-CAM&rdquo; to generate the
                      spatial attention map.
                    </div>
                  )}
                </div>
              </div>

              {result && topPred && (
                <>
                  <div className="controls-row">
                    <label>
                      Inspect Class Grad-CAM:
                      <select
                        value={targetClassIdx}
                        onChange={(e) => setTargetClassIdx(Number(e.target.value))}
                      >
                        {result.classNames.map((name, i) => (
                          <option key={name} value={i}>
                            {name} ({(result.probs[i] * 100).toFixed(1)}%)
                          </option>
                        ))}
                      </select>
                    </label>
                    <label>
                      Heatmap Opacity ({Math.round(alpha * 100)}%):
                      <input
                        type="range"
                        min={0.15}
                        max={0.85}
                        step={0.05}
                        value={alpha}
                        onChange={(e) => setAlpha(Number(e.target.value))}
                      />
                    </label>
                    <span className="mono" style={{ color: 'var(--dim)', marginLeft: 'auto' }}>
                      Inference: {result.inferenceMs} ms
                    </span>
                  </div>

                  <div className="result-banner">
                    <div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
                        Predicted Class
                      </div>
                      <div style={{ fontSize: '1.3rem', fontWeight: 700 }}>
                        {topPred.meta?.label ?? topPred.id}{' '}
                        <span className="mono" style={{ fontSize: '0.9rem', color: 'var(--accent)' }}>
                          ({topPred.id})
                        </span>
                      </div>
                      <div style={{ fontSize: '0.84rem', color: 'var(--muted)' }}>
                        {topPred.meta?.description}
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <div style={{ fontSize: '0.76rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
                        Confidence
                      </div>
                      <div className="mono" style={{ fontSize: '1.8rem', fontWeight: 700, color: topPred.meta?.accent }}>
                        {(topPred.prob * 100).toFixed(2)}%
                      </div>
                    </div>
                  </div>

                  <div className="prob-list">
                    {result.classNames
                      .map((name, idx) => ({ name, prob: result.probs[idx] }))
                      .sort((a, b) => b.prob - a.prob)
                      .map((item) => {
                        const meta = CLASS_INFO[item.name];
                        return (
                          <div className="prob-row" key={item.name}>
                            <span className="mono">{item.name}</span>
                            <div className="prob-bar-bg">
                              <div
                                className="prob-bar-fill"
                                style={{
                                  width: `${Math.max(1, item.prob * 100)}%`,
                                  background: meta?.accent ?? '#2dd4bf',
                                }}
                              />
                            </div>
                            <span className="mono" style={{ textAlign: 'right' }}>
                              {(item.prob * 100).toFixed(2)}%
                            </span>
                          </div>
                        );
                      })}
                  </div>
                </>
              )}
            </>
          )}
        </section>
      )}

      {tab === 'benchmarks' && (
        <section className="panel">
          <h3 className="panel-title">Untouched Test Set Benchmark (3,573 Images)</h3>
          <p className="panel-desc">
            All runs executed on Kaggle (TensorFlow 2.21.0, 2× GPU, mixed_float16, batch size 16,
            dropout 0.35, label smoothing 0.05) with zero cross-split source-tile leakage.
          </p>

          <div className="table-wrap" style={{ marginBottom: 24 }}>
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Mode</th>
                  <th>Stage</th>
                  <th>Test Acc</th>
                  <th>Macro Prec</th>
                  <th>Macro Rec</th>
                  <th>Macro F1</th>
                  <th>Val Loss</th>
                  <th>Val Acc</th>
                </tr>
              </thead>
              <tbody>
                {BENCHMARK_ROWS.map((r) => (
                  <tr key={`${r.model}-${r.stage}`} className={r.highlight ? 'highlight' : ''}>
                    <td>{r.model}</td>
                    <td className="mono">{r.mode}</td>
                    <td>{r.stage}</td>
                    <td className="mono">{(r.testAcc * 100).toFixed(2)}%</td>
                    <td className="mono">{r.macroPrecision.toFixed(4)}</td>
                    <td className="mono">{r.macroRecall.toFixed(4)}</td>
                    <td className="mono">{r.macroF1.toFixed(4)}</td>
                    <td className="mono">{r.valLoss !== null ? r.valLoss.toFixed(4) : '—'}</td>
                    <td className="mono">
                      {r.valAcc !== null ? `${(r.valAcc * 100).toFixed(2)}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h3 className="panel-title">Per-Class Test Performance</h3>
          <p className="panel-desc">
            Colon and benign lung tissues achieve ~99–100% F1. Remaining errors occur mainly between{' '}
            <span className="mono">lung_aca</span> and <span className="mono">lung_scc</span> due to
            overlapping glandular/squamous morphology.
          </p>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Category</th>
                  <th>Support</th>
                  <th>ResNet50 Precision</th>
                  <th>ResNet50 Recall</th>
                  <th>ResNet50 F1</th>
                  <th>Ensemble F1</th>
                </tr>
              </thead>
              <tbody>
                {PER_CLASS_ROWS.map((row) => {
                  const meta = CLASS_INFO[row.classId];
                  return (
                    <tr key={row.classId}>
                      <td className="mono">{row.classId}</td>
                      <td>{meta?.category}</td>
                      <td className="mono">{row.support}</td>
                      <td className="mono">{row.resnetPrecision.toFixed(4)}</td>
                      <td className="mono">{row.resnetRecall.toFixed(4)}</td>
                      <td className="mono">{row.resnetF1.toFixed(4)}</td>
                      <td className="mono">{row.ensembleF1.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {tab === 'figures' && (
        <section className="panel">
          <h3 className="panel-title">Exported Kaggle Figures &amp; Grad-CAM Examples</h3>
          <p className="panel-desc">
            Direct artifacts generated during the leakage-controlled LC25000 training run.
          </p>

          <div className="filter-row">
            {(['All', 'Confusion Matrix', 'Training Curves', 'Grad-CAM (Kaggle)'] as const).map(
              (group) => (
                <button
                  key={group}
                  className={`tab-btn ${figFilter === group ? 'active' : ''}`}
                  onClick={() => setFigFilter(group)}
                >
                  {group}
                </button>
              ),
            )}
          </div>

          <div className="gallery-grid">
            {filteredFigures.map((fig) => (
              <figure className="figure-card" key={fig.id}>
                <img src={fig.src} alt={fig.title} loading="lazy" />
                <figcaption className="figure-meta">
                  <h4>{fig.title}</h4>
                  <p>{fig.caption}</p>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}

      {tab === 'methodology' && (
        <section className="panel">
          <h3 className="panel-title">Zero-Cost Production Architecture</h3>
          <p className="panel-desc">
            Built so the live web demo stays online permanently at $0/month without sleep timeouts
            or server GPU costs.
          </p>

          <div className="kpi-grid" style={{ marginBottom: 20 }}>
            <div className="kpi">
              <div className="kpi-label">Source &amp; Results</div>
              <div className="kpi-val" style={{ fontSize: '1.15rem' }}>GitHub</div>
              <div className="kpi-sub">Notebook, metrics &amp; web source</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Static Website</div>
              <div className="kpi-val" style={{ fontSize: '1.15rem' }}>Cloudflare Pages</div>
              <div className="kpi-sub">Global CDN · $0/mo · no sleep</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Model Storage</div>
              <div className="kpi-val" style={{ fontSize: '1.15rem' }}>Hugging Face Hub</div>
              <div className="kpi-sub">ONNX + Grad-CAM head weights</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Compute Engine</div>
              <div className="kpi-val" style={{ fontSize: '1.15rem' }}>Visitor Browser</div>
              <div className="kpi-sub">ONNX Runtime Web (WASM)</div>
            </div>
          </div>

          <h4 style={{ marginBottom: 8 }}>Exact Analytical Grad-CAM (No Backend Needed)</h4>
          <p style={{ color: 'var(--muted)', fontSize: '0.9rem', marginBottom: 14 }}>
            The exported ONNX model strips training augmentation and dropout, returning{' '}
            <span className="mono">probs [1, 5]</span>,{' '}
            <span className="mono">conv_out [1, 7, 7, 2048]</span>, and{' '}
            <span className="mono">hidden [1, 256]</span> in one forward pass. Because the
            classifier head is <span className="mono">GAP → Dense(256, ReLU) → Dense(5, softmax)</span>,
            the exact gradient of any class probability with respect to the last convolutional
            feature map is computed analytically in TypeScript using the exported head weights (
            <span className="mono">gradcam_head.bin</span>), matching TensorFlow{' '}
            <span className="mono">GradientTape</span> Grad-CAM.
          </p>

          <h4 style={{ marginBottom: 8 }}>Leakage-Controlled Dataset Split (LC25000)</h4>
          <ul style={{ color: 'var(--muted)', fontSize: '0.9rem', paddingLeft: 20 }}>
            <li>25,000 balanced histopathology tiles (5,000 per class), resized to 224 × 224.</li>
            <li>
              Grouped by original source tile (<span className="mono">source_tile_group_70_15_15</span>):{' '}
              <strong>17,606 train</strong> · <strong>3,821 validation</strong> ·{' '}
              <strong>3,573 test</strong>.
            </li>
            <li>
              CLAHE-Otsu ablation confirmed RGB staining information significantly outperforms
              binarized Otsu masks (EfficientNetB0: <strong>96.95%</strong> RGB vs.{' '}
              <strong>85.45%</strong> Otsu).
            </li>
          </ul>
        </section>
      )}

      <footer className="footer">
        <span>Histopathological Image Classification · LC25000</span>
        <span>
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            View Source &amp; Notebook on GitHub
          </a>
        </span>
      </footer>
    </div>
  );
}
