"""Histopathological Image Classification Studio — Clinical Research Interface.

Clean, emoji-free Streamlit interface for:
1. Interactive 4-stage sequential image preprocessing (Grayscale -> Gaussian Blur -> CLAHE -> Otsu)
2. Corrected float64 image quality metrics (MSE, RMSE, PSNR, SSIM)
3. Batch screening with downloadable PDF and CSV reports
4. Benchmarks, ablation results, and dataset audit
5. Automatic live CNN inference and Grad-CAM overlay when `models/best_model.keras` is loaded
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    BACKBONE_BENCHMARK,
    BEST_MODEL_CM_PATH,
    BEST_MODEL_CURVES_PATH,
    BEST_MODEL_REPORT_PATH,
    CLAHE_CLIP_LIMIT,
    CLASS_METADATA,
    DEFAULT_INPUT_MODE,
    ENSEMBLE_CM_PATH,
    ENSEMBLE_METRICS_PATH,
    ENSEMBLE_REPORT_PATH,
    FIGURES_DIR,
    GAUSSIAN_KERNEL_SIZE,
    MEDICAL_DISCLAIMER,
    METRICS_CSV_PATH,
    RUN_METADATA_PATH,
    TEST_METRICS_PATH,
    VAL_COMPARISON_PATH,
)
from src.predict import HistopathologyPredictor
from src.preprocess import compute_image_quality_metrics, run_preprocessing_pipeline
from src.report_generator import generate_pdf_report, records_to_csv_bytes

st.set_page_config(
    page_title="Histopathology Screening Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global canvas and typography */
    .stApp {
        background: linear-gradient(180deg, #F1F5F9 0%, #F8FAFC 100%);
        color: #1A2332;
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    }

    /* Hide default Streamlit footer and menu clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.8rem;
        max-width: 1280px;
    }

    /* Hero clinical header banner */
    .app-header {
        background: linear-gradient(135deg, #0B2545 0%, #134074 60%, #0D6E6E 100%);
        border-radius: 12px;
        padding: 1.65rem 1.9rem;
        margin-bottom: 1.35rem;
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1.2rem;
        box-shadow: 0 10px 28px rgba(11, 37, 69, 0.14);
        color: #FFFFFF;
    }
    .app-header-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #A7D8D8;
        margin-bottom: 0.35rem;
    }
    .app-header-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .app-header-sub {
        font-size: 0.9rem;
        color: #DCE6F2;
        margin: 0 0 0.9rem 0;
        max-width: 720px;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F8FAFC;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .status-pill {
        display: inline-block;
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        white-space: nowrap;
        text-transform: uppercase;
    }
    .status-ready {
        background-color: #D1FAE5;
        color: #065F46;
        border: 1px solid #6EE7B7;
    }
    .status-demo {
        background-color: rgba(255, 255, 255, 0.92);
        color: #0B2545;
        border: 1px solid #CBD5E1;
    }

    /* Section labels */
    .section-heading {
        font-size: 1.04rem;
        font-weight: 700;
        color: #0B2545;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.4rem;
        margin: 1.4rem 0 0.9rem 0;
        letter-spacing: -0.01em;
    }

    /* Metric cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #134074;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0B2545;
        line-height: 1.15;
    }
    .metric-note {
        font-size: 0.74rem;
        color: #0D6E6E;
        font-weight: 500;
        margin-top: 0.25rem;
    }

    /* Clean prediction summary card */
    .prediction-card {
        background: #FFFFFF;
        border: 1px solid #DDE3EC;
        border-top: 4px solid #0D6E6E;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }
    .pred-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #0B2545;
        margin: 0 0 0.4rem 0;
    }
    .pred-meta {
        font-size: 0.88rem;
        color: #475569;
        margin: 0.2rem 0;
    }

    /* Notice & model info boxes */
    .notice-box {
        background: #FFFFFF;
        border: 1px solid #DCE4EF;
        border-left: 4px solid #134074;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        font-size: 0.87rem;
        color: #334155;
        margin: 0.75rem 0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        line-height: 1.5;
    }
    .sidebar-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        font-size: 0.8rem;
        color: #334155;
        line-height: 1.45;
        margin-bottom: 0.75rem;
    }
    .disclaimer-box {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #991B1B;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        font-size: 0.77rem;
        color: #7F1D1D;
        margin-top: 0.9rem;
        line-height: 1.45;
    }

    /* Sidebar refinement */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0B2545;
        margin-bottom: 0.5rem;
    }

    /* Pill-style tabs */
    div[data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #FFFFFF;
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    button[data-baseweb="tab"] {
        font-size: 0.88rem;
        font-weight: 600;
        color: #475569;
        padding: 0.5rem 1rem;
        border-radius: 7px;
        border-bottom: none !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0B2545;
        color: #FFFFFF !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 7px;
        font-weight: 600;
        font-size: 0.86rem;
        border: 1px solid #CBD5E1;
        padding: 0.48rem 1.05rem;
        transition: all 0.15s ease;
    }
    .stDownloadButton > button {
        background-color: #0B2545;
        color: #FFFFFF;
        border-color: #0B2545;
    }
    .stDownloadButton > button:hover {
        background-color: #134074;
        color: #FFFFFF;
        border-color: #134074;
    }
</style>
"""


@st.cache_resource
def load_predictor() -> HistopathologyPredictor:
    return HistopathologyPredictor()


@st.cache_data
def load_dataset_metrics_summary() -> dict | None:
    if not METRICS_CSV_PATH.exists():
        return None
    df = pd.read_csv(METRICS_CSV_PATH)
    mse_col = "mse_gray_vs_otsu" if "mse_gray_vs_otsu" in df.columns else "MSE"
    rmse_col = "rmse_gray_vs_otsu" if "rmse_gray_vs_otsu" in df.columns else "RMSE"
    psnr_col = "psnr_gray_vs_otsu_db" if "psnr_gray_vs_otsu_db" in df.columns else "PSNR"
    ssim_col = "ssim_gray_vs_otsu" if "ssim_gray_vs_otsu" in df.columns else "SSIM"
    return {
        "rows": len(df),
        "mean_mse": float(df[mse_col].mean()),
        "mean_rmse": float(df[rmse_col].mean()),
        "mean_psnr": float(df[psnr_col].mean()),
        "mean_ssim": float(df[ssim_col].mean()),
        "sample": df.head(15),
    }


@st.cache_data
def load_authentic_benchmarks() -> tuple[pd.DataFrame, dict | None]:
    meta = None
    if RUN_METADATA_PATH.exists():
        meta = json.loads(RUN_METADATA_PATH.read_text(encoding="utf-8"))

    rows = []
    if ENSEMBLE_METRICS_PATH.exists():
        ens = json.loads(ENSEMBLE_METRICS_PATH.read_text(encoding="utf-8"))
        rows.append(
            {
                "Model": "RGB Soft-Voting Ensemble (5 models)",
                "Mode": "RGB",
                "Stage": "Ensemble",
                "Test Acc": round(float(ens["accuracy"]), 4),
                "Macro Precision": round(float(ens["macro_precision"]), 4),
                "Macro Recall": round(float(ens["macro_recall"]), 4),
                "Macro F1": round(float(ens["macro_f1"]), 4),
                "Val Loss": None,
                "Val Acc": None,
            }
        )

    if TEST_METRICS_PATH.exists() and VAL_COMPARISON_PATH.exists():
        tdf = pd.read_csv(TEST_METRICS_PATH)
        vdf = pd.read_csv(VAL_COMPARISON_PATH)
        for i in range(len(tdf)):
            trow = tdf.iloc[i]
            stage = "Frozen"
            if i < len(vdf):
                stage = "Fine-tuned" if str(vdf.iloc[i].get("run_type", "")) == "fine_tuned" else "Frozen"
            rows.append(
                {
                    "Model": str(trow["model_name"]),
                    "Mode": str(trow["image_mode"]),
                    "Stage": stage,
                    "Test Acc": round(float(trow["accuracy"]), 4),
                    "Macro Precision": round(float(trow["macro_precision"]), 4),
                    "Macro Recall": round(float(trow["macro_recall"]), 4),
                    "Macro F1": round(float(trow["macro_f1"]), 4),
                    "Val Loss": round(float(trow["val_loss"]), 4),
                    "Val Acc": round(float(trow["val_accuracy"]), 4),
                }
            )
    else:
        rows = BACKBONE_BENCHMARK

    return pd.DataFrame(rows), meta


@st.cache_data
def load_per_class_report(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    report = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for cls_name in ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]:
        if cls_name in report:
            item = report[cls_name]
            rows.append(
                {
                    "Class": cls_name,
                    "Precision": round(float(item["precision"]), 4),
                    "Recall": round(float(item["recall"]), 4),
                    "F1-Score": round(float(item["f1-score"]), 4),
                    "Support": int(item["support"]),
                }
            )
    return pd.DataFrame(rows)


def make_synthetic_sample(size: int = 256, seed: int = 42) -> Image.Image:
    """Create a synthetic H&E-like tissue patch for interface verification."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[..., 0] = 225 + rng.normal(0, 10, (size, size))
    canvas[..., 1] = 175 + rng.normal(0, 12, (size, size))
    canvas[..., 2] = 205 + rng.normal(0, 10, (size, size))

    yy, xx = np.ogrid[:size, :size]
    for _ in range(38):
        cy = int(rng.integers(14, size - 14))
        cx = int(rng.integers(14, size - 14))
        r = int(rng.integers(6, 15))
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        canvas[mask, 0] = rng.integers(70, 115)
        canvas[mask, 1] = rng.integers(35, 70)
        canvas[mask, 2] = rng.integers(110, 160)

    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")


def render_metric_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{note_html}'
        f'</div>'
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    predictor = load_predictor()

    pill_class = "status-ready" if predictor.is_ready else "status-demo"
    pill_text = "Model Loaded" if predictor.is_ready else "Preprocessing Mode"

    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <div class="app-header-eyebrow">LC25000 Clinical Research Prototype</div>
                <div class="app-header-title">Histopathological Image Classification Studio</div>
                <p class="app-header-sub">
                    Leakage-controlled transfer learning across lung &amp; colon tissue classes,
                    4-stage CLAHE-Otsu preprocessing analysis, Grad-CAM explainability, and PDF reporting.
                </p>
                <div class="hero-badges">
                    <span class="hero-badge">Ensemble Acc: 97.82%</span>
                    <span class="hero-badge">ResNet50 Fine-Tuned: 97.65%</span>
                    <span class="hero-badge">Group Split: 70 / 15 / 15</span>
                    <span class="hero-badge">25,000 Balanced Images</span>
                </div>
            </div>
            <div>
                <span class="status-pill {pill_class}">{pill_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('<div class="sidebar-title">Pipeline Controls</div>', unsafe_allow_html=True)
        gaussian_kernel = st.select_slider(
            "Gaussian Blur Kernel", options=[3, 5, 7, 9], value=GAUSSIAN_KERNEL_SIZE
        )
        clip_limit = st.slider(
            "CLAHE Clip Limit", min_value=1.0, max_value=6.0, value=float(CLAHE_CLIP_LIMIT), step=0.5
        )
        tile_grid_dim = st.select_slider("CLAHE Tile Grid Size", options=[4, 8, 16], value=8)
        input_mode_options = ["rgb", "otsu", "clahe", "grayscale"]
        default_idx = (
            input_mode_options.index(DEFAULT_INPUT_MODE)
            if DEFAULT_INPUT_MODE in input_mode_options
            else 0
        )
        input_mode = st.selectbox(
            "Model Input Mode",
            options=input_mode_options,
            index=default_idx,
            help="best_model.keras (fine-tuned ResNet50) was trained on RGB images.",
        )
        with_gradcam = st.checkbox("Enable Grad-CAM Overlay", value=True)

        st.divider()
        st.markdown('<div class="sidebar-title">Active Model & Status</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sidebar-card">'
            f'<strong>Model:</strong> Fine-tuned ResNet50 (RGB)<br>'
            f'<strong>Test Acc:</strong> 97.65% &nbsp;|&nbsp; <strong>Val Acc:</strong> 98.85%<br>'
            f'<strong>Status:</strong> {predictor.status_message}'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="disclaimer-box">{MEDICAL_DISCLAIMER}</div>',
            unsafe_allow_html=True,
        )

    mode_label = (
        "Live Inference (Keras Model)"
        if predictor.is_ready
        else "Preprocessing and Quality Analysis Mode"
    )

    tab_single, tab_batch, tab_bench, tab_guide = st.tabs(
        [
            "Single Image Analyzer",
            "Batch Screening",
            "Benchmarks and Results",
            "Architecture and Setup",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Image Analyzer
    # ------------------------------------------------------------------
    with tab_single:
        col_up, col_demo = st.columns([2.2, 1.1])
        with col_up:
            uploaded = st.file_uploader(
                "Upload histopathological image (JPG, PNG, BMP, TIF)",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            )
        with col_demo:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            use_demo = st.button("Load Demo Patch", use_container_width=True)

        if uploaded is not None:
            image = Image.open(uploaded)
            image_name = uploaded.name
        elif use_demo or st.session_state.get("use_demo_patch", False):
            st.session_state["use_demo_patch"] = True
            image = make_synthetic_sample()
            image_name = "synthetic_tissue_demo.png"
        else:
            image = None
            image_name = ""

        if image is None:
            st.markdown(
                '<div class="notice-box">'
                "Upload a lung or colon biopsy image above, or select <strong>Load Demo Patch</strong> "
                "to inspect the 4-stage preprocessing pipeline, corrected float64 quality metrics, and PDF report export."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            prep = run_preprocessing_pipeline(
                image,
                gaussian_kernel=gaussian_kernel,
                clip_limit=clip_limit,
                tile_grid=(tile_grid_dim, tile_grid_dim),
            )
            metrics = compute_image_quality_metrics(prep.grayscale, prep.otsu)

            st.markdown(
                f'<div class="section-heading">Preprocessing Stages — {image_name} (backend: {prep.backend})</div>',
                unsafe_allow_html=True,
            )
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.image(prep.rgb, caption="1. Original RGB", use_container_width=True)
            c2.image(prep.grayscale, caption="2. Grayscale", use_container_width=True)
            c3.image(prep.blurred, caption=f"3. Gaussian ({gaussian_kernel}x{gaussian_kernel})", use_container_width=True)
            c4.image(prep.clahe, caption=f"4. CLAHE (clip={clip_limit})", use_container_width=True)
            c5.image(prep.otsu, caption=f"5. Otsu Mask (T={prep.otsu_threshold:.0f})", use_container_width=True)

            st.markdown(
                '<div class="section-heading">Image Quality Metrics (float64)</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(
                render_metric_card("Mean Squared Error", f"{metrics['MSE']:,.1f}", "Computed in float64"),
                unsafe_allow_html=True,
            )
            m2.markdown(
                render_metric_card("Root Mean Squared Error", f"{metrics['RMSE']:.2f}", "Grayscale vs Otsu mask"),
                unsafe_allow_html=True,
            )
            m3.markdown(
                render_metric_card("PSNR", f"{metrics['PSNR']:.2f} dB", "Peak signal-to-noise ratio"),
                unsafe_allow_html=True,
            )
            m4.markdown(
                render_metric_card("SSIM", f"{metrics['SSIM']:.4f}", "Structural similarity index"),
                unsafe_allow_html=True,
            )

            record = {
                "Image": image_name,
                "Prediction": "Model not loaded",
                "Confidence": None,
                "Otsu_Threshold": prep.otsu_threshold,
                **metrics,
            }

            if predictor.is_ready:
                pred = predictor.predict(prep, input_mode=input_mode, with_gradcam=with_gradcam)
                if pred is not None:
                    meta = CLASS_METADATA.get(pred.predicted_class, {})
                    record["Prediction"] = pred.predicted_class
                    record["Confidence"] = pred.confidence

                    st.markdown(
                        '<div class="section-heading">Classification Result and Explainability</div>',
                        unsafe_allow_html=True,
                    )
                    p_left, p_right = st.columns([1.25, 1])
                    with p_left:
                        label = meta.get("label", pred.predicted_class)
                        category = meta.get("category", "Unknown")
                        risk = meta.get("risk", "Unknown")
                        desc = meta.get("description", "")
                        st.markdown(
                            f"""
                            <div class="prediction-card">
                                <div class="pred-title">{label} ({pred.predicted_class})</div>
                                <div class="pred-meta"><strong>Confidence:</strong> {pred.confidence * 100:.2f}%</div>
                                <div class="pred-meta"><strong>Category:</strong> {category} &nbsp;|&nbsp; <strong>Risk Level:</strong> {risk}</div>
                                <div class="pred-meta">{desc}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        prob_df = (
                            pd.DataFrame(
                                [{"Class": k, "Probability": v} for k, v in pred.probabilities.items()]
                            )
                            .sort_values("Probability", ascending=False)
                            .set_index("Class")
                        )
                        st.bar_chart(prob_df, color="#0F2C59")
                    with p_right:
                        if pred.gradcam_overlay is not None:
                            st.image(
                                pred.gradcam_overlay,
                                caption="Grad-CAM Attention Overlay",
                                use_container_width=True,
                            )
                        else:
                            st.markdown(
                                '<div class="notice-box">Grad-CAM heatmap is unavailable for this model architecture.</div>',
                                unsafe_allow_html=True,
                            )
            else:
                st.markdown(
                    '<div class="notice-box">'
                    "Live predictions are inactive because <code>models/best_model.keras</code> is not present yet. "
                    "Train the model using <code>src/train.py</code> (see the <strong>Architecture and Setup</strong> tab) "
                    "and place <code>best_model.keras</code> in <code>models/</code> to enable classification and Grad-CAM."
                    "</div>",
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="section-heading">Export Report</div>', unsafe_allow_html=True)
            d1, d2, _ = st.columns([1.6, 1.6, 1.8])
            with d1:
                st.download_button(
                    label="Download PDF Report",
                    data=generate_pdf_report([record], mode_label=mode_label),
                    file_name=f"screening_report_{image_name}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    label="Download CSV Metrics",
                    data=records_to_csv_bytes([record]),
                    file_name=f"screening_metrics_{image_name}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # TAB 2: Batch Screening
    # ------------------------------------------------------------------
    with tab_batch:
        st.markdown('<div class="section-heading">Batch Image Screening</div>', unsafe_allow_html=True)
        batch_files = st.file_uploader(
            "Upload multiple histopathological images",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            records = []
            progress = st.progress(0.0)
            for idx, bf in enumerate(batch_files):
                with Image.open(bf) as im:
                    prep = run_preprocessing_pipeline(
                        im,
                        gaussian_kernel=gaussian_kernel,
                        clip_limit=clip_limit,
                        tile_grid=(tile_grid_dim, tile_grid_dim),
                    )
                qm = compute_image_quality_metrics(prep.grayscale, prep.otsu)
                pred_label = "Model not loaded"
                conf = None
                if predictor.is_ready:
                    pred = predictor.predict(prep, input_mode=input_mode, with_gradcam=False)
                    if pred is not None:
                        pred_label = pred.predicted_class
                        conf = pred.confidence

                records.append(
                    {
                        "Image": bf.name,
                        "Prediction": pred_label,
                        "Confidence": conf,
                        "Otsu_Threshold": prep.otsu_threshold,
                        **qm,
                    }
                )
                progress.progress((idx + 1) / len(batch_files))

            st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)

            b1, b2, _ = st.columns([1.7, 1.7, 1.6])
            with b1:
                st.download_button(
                    "Download Batch PDF Report",
                    data=generate_pdf_report(records, mode_label=mode_label),
                    file_name="batch_screening_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with b2:
                st.download_button(
                    "Download Batch CSV",
                    data=records_to_csv_bytes(records),
                    file_name="batch_screening_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            st.markdown(
                '<div class="notice-box">'
                "Upload two or more tissue patch images to run batch preprocessing, compute quality metrics, "
                "and export a combined PDF or CSV screening report."
                "</div>",
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # TAB 3: Benchmarks and Model Results (Authentic Kaggle Run)
    # ------------------------------------------------------------------
    with tab_bench:
        df_backbone, run_meta = load_authentic_benchmarks()

        st.markdown(
            '<div class="section-heading">Untouched Test Split Results (3,573 Images, Leakage-Controlled Split)</div>',
            unsafe_allow_html=True,
        )
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.markdown(
            render_metric_card("Best Ensemble Acc", "97.82%", "5-model RGB soft-voting"),
            unsafe_allow_html=True,
        )
        kpi2.markdown(
            render_metric_card("Best Single Model", "97.65%", "Fine-tuned ResNet50 (RGB)"),
            unsafe_allow_html=True,
        )
        kpi3.markdown(
            render_metric_card("Split Strategy", "Group 70/15/15", "Zero augmented-tile leakage"),
            unsafe_allow_html=True,
        )
        kpi4.markdown(
            render_metric_card("Dataset Size", "25,000", "5 classes × 5,000 images"),
            unsafe_allow_html=True,
        )

        st.dataframe(df_backbone, use_container_width=True, hide_index=True)

        chart_df = df_backbone.copy()
        chart_df["Label"] = chart_df["Model"] + " (" + chart_df["Mode"] + ", " + chart_df["Stage"] + ")"
        st.bar_chart(
            chart_df.set_index("Label")[["Test Acc", "Macro F1"]],
            color=["#0F2C59", "#0D6E6E"],
        )

        st.markdown(
            '<div class="section-heading">Per-Class Test Performance (Precision / Recall / F1)</div>',
            unsafe_allow_html=True,
        )
        rep_choice = st.radio(
            "Select evaluation report",
            options=["RGB Soft-Voting Ensemble", "Fine-tuned ResNet50 (best_model.keras)"],
            horizontal=True,
        )
        rep_path = ENSEMBLE_REPORT_PATH if "Ensemble" in rep_choice else BEST_MODEL_REPORT_PATH
        per_class_df = load_per_class_report(str(rep_path))
        if per_class_df is not None:
            st.dataframe(per_class_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-heading">Confusion Matrices & Training Curves Explorer</div>', unsafe_allow_html=True)
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            cm_files = sorted(FIGURES_DIR.glob("confusion_matrix_*.png")) if FIGURES_DIR.exists() else []
            if cm_files:
                cm_names = [p.name for p in cm_files]
                default_cm = cm_names.index(ENSEMBLE_CM_PATH.name) if ENSEMBLE_CM_PATH.name in cm_names else 0
                cm_sel = st.selectbox("Confusion Matrix", options=cm_names, index=default_cm)
                st.image(str(FIGURES_DIR / cm_sel), caption=cm_sel, use_container_width=True)
        with col_p2:
            curve_files = sorted(FIGURES_DIR.glob("training_curves_*.png")) if FIGURES_DIR.exists() else []
            if curve_files:
                curve_names = [p.name for p in curve_files]
                default_cv = curve_names.index(BEST_MODEL_CURVES_PATH.name) if BEST_MODEL_CURVES_PATH.name in curve_names else 0
                cv_sel = st.selectbox("Training Curves", options=curve_names, index=default_cv)
                st.image(str(FIGURES_DIR / cv_sel), caption=cv_sel, use_container_width=True)

        if FIGURES_DIR.exists():
            gradcam_files = sorted(FIGURES_DIR.glob("gradcam_*.png"))
            if gradcam_files:
                st.markdown('<div class="section-heading">Exported Grad-CAM Samples (Fine-tuned ResNet50)</div>', unsafe_allow_html=True)
                gc_choice = st.selectbox(
                    "Select class Grad-CAM figure",
                    options=[p.name for p in gradcam_files],
                )
                st.image(str(FIGURES_DIR / gc_choice), caption=f"Grad-CAM: {gc_choice}", use_container_width=True)

        summary = load_dataset_metrics_summary()
        if summary is not None:
            st.markdown(
                '<div class="section-heading">CLAHE-Otsu image_metrics.csv Summary (25,000 Images, float64)</div>',
                unsafe_allow_html=True,
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.markdown(render_metric_card("Total Rows", f"{summary['rows']:,}", "0 preprocessing failures"), unsafe_allow_html=True)
            a2.markdown(render_metric_card("Mean MSE (f64)", f"{summary['mean_mse']:,.1f}", "Grayscale vs Otsu mask"), unsafe_allow_html=True)
            a3.markdown(render_metric_card("Mean PSNR", f"{summary['mean_psnr']:.2f} dB"), unsafe_allow_html=True)
            a4.markdown(render_metric_card("Mean SSIM", f"{summary['mean_ssim']:.4f}"), unsafe_allow_html=True)
            with st.expander("Preview first 15 rows of image_metrics.csv"):
                st.dataframe(summary["sample"], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: Architecture and Setup
    # ------------------------------------------------------------------
    with tab_guide:
        st.markdown('<div class="section-heading">Target Classes (LC25000 Dataset)</div>', unsafe_allow_html=True)
        meta_rows = [
            {
                "Class ID": k,
                "Name": v["label"],
                "Organ": v["organ"],
                "Category": v["category"],
                "Risk Level": v["risk"],
            }
            for k, v in CLASS_METADATA.items()
        ]
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)

        st.markdown('<div class="section-heading">Authentic Training Run Configuration</div>', unsafe_allow_html=True)
        _, run_meta = load_authentic_benchmarks()
        if run_meta:
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(
                    f"""
                    - **Split Method:** `{run_meta.get('split_method', 'source_tile_group_70_15_15')}`
                    - **Split Counts:** `{run_meta.get('split_counts', {})}`
                    - **Image Size / Batch Size:** `{run_meta.get('image_size', [224, 224])}` / `{run_meta.get('batch_size', 16)}`
                    - **Backbones:** `{', '.join(run_meta.get('backbones', []))}`
                    """
                )
            with c_right:
                st.markdown(
                    f"""
                    - **TensorFlow Version:** `{run_meta.get('tensorflow_version', '2.21.0')}`
                    - **Head / Fine-Tune Max Epochs:** `{run_meta.get('head_epochs_max', 5)}` / `{run_meta.get('fine_tune_epochs_max', 10)}`
                    - **Head / Fine-Tune LR:** `{run_meta.get('head_learning_rate', 1e-3)}` / `{run_meta.get('fine_tune_learning_rate', 1e-5)}`
                    - **Dropout / Label Smoothing:** `{run_meta.get('dropout_rate', 0.35)}` / `{run_meta.get('label_smoothing', 0.05)}`
                    """
                )

        st.markdown('<div class="section-heading">How to Run Locally (Live Inference + Grad-CAM)</div>', unsafe_allow_html=True)
        st.code(
            """# 1. For live Keras inference + Grad-CAM, use Python 3.10-3.12:
pip install -r requirements-train.txt

# 2. Place exported Kaggle weights in models/:
#    models/best_model.keras        (fine-tuned ResNet50 RGB)
#    models/class_names.json

# 3. Launch the Streamlit web app:
python -m streamlit run app.py

# 4. Run pipeline unit tests:
python -m tests.test_pipeline""",
            language="bash",
        )
        st.markdown(
            f'<div class="disclaimer-box">{MEDICAL_DISCLAIMER}</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
