"""Interactive Streamlit Web App for Histopathological Image Classification.

Works out-of-the-box for interactive 4-stage preprocessing, corrected float64
image quality analysis, batch PDF/CSV reporting, and benchmark visualization.
Automatically unlocks live CNN predictions and Grad-CAM heatmaps when
`models/best_model.keras` is present and TensorFlow is installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    ABLATION_RESULTS,
    ACCURACY_PLOT_PATH,
    BACKBONE_BENCHMARK,
    CLAHE_CLIP_LIMIT,
    CLASS_METADATA,
    CONFUSION_MATRIX_PATH,
    GAUSSIAN_KERNEL_SIZE,
    MEDICAL_DISCLAIMER,
    METRICS_CSV_PATH,
)
from src.predict import HistopathologyPredictor
from src.preprocess import compute_image_quality_metrics, run_preprocessing_pipeline
from src.report_generator import generate_pdf_report, records_to_csv_bytes

st.set_page_config(
    page_title="Histopathology AI Screening Studio",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> HistopathologyPredictor:
    return HistopathologyPredictor()


@st.cache_data
def load_dataset_metrics_summary() -> dict | None:
    if not METRICS_CSV_PATH.exists():
        return None
    df = pd.read_csv(METRICS_CSV_PATH)
    return {
        "rows": len(df),
        "mean_mse": float(df["MSE"].mean()),
        "mean_rmse": float(df["RMSE"].mean()),
        "mean_psnr": float(df["PSNR"].mean()),
        "mean_ssim": float(df["SSIM"].mean()),
        "sample": df.head(15),
    }


def make_synthetic_sample(size: int = 256, seed: int = 42) -> Image.Image:
    """Create a synthetic H&E-like tissue patch for quick UI testing."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    # Pinkish cytoplasm background
    canvas[..., 0] = 225 + rng.normal(0, 10, (size, size))
    canvas[..., 1] = 175 + rng.normal(0, 12, (size, size))
    canvas[..., 2] = 205 + rng.normal(0, 10, (size, size))

    yy, xx = np.ogrid[:size, :size]
    for _ in range(38):
        cy = int(rng.integers(14, size - 14))
        cx = int(rng.integers(14, size - 14))
        r = int(rng.integers(6, 15))
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        # Dark purple nuclei
        canvas[mask, 0] = rng.integers(70, 115)
        canvas[mask, 1] = rng.integers(35, 70)
        canvas[mask, 2] = rng.integers(110, 160)

    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    predictor = load_predictor()

    st.title("🔬 Histopathological Image Classification Studio")
    st.caption(
        "Sequential Image Processing (Grayscale → Gaussian Blur → CLAHE → Otsu) "
        "+ Transfer Learning (EfficientNetB0) + Explainable AI (Grad-CAM) + PDF Reporting"
    )

    with st.sidebar:
        st.header("Pipeline Controls")
        gaussian_kernel = st.select_slider(
            "Gaussian Blur Kernel", options=[3, 5, 7, 9], value=GAUSSIAN_KERNEL_SIZE
        )
        clip_limit = st.slider(
            "CLAHE Clip Limit", min_value=1.0, max_value=6.0, value=float(CLAHE_CLIP_LIMIT), step=0.5
        )
        tile_grid_dim = st.select_slider("CLAHE Tile Grid Size", options=[4, 8, 16], value=8)
        input_mode = st.selectbox(
            "Model Input Mode",
            options=["otsu", "clahe", "grayscale", "rgb"],
            index=0,
            help="Select which representation to pass to the CNN model when loaded.",
        )
        with_gradcam = st.checkbox("Enable Grad-CAM Overlay", value=True)

        st.divider()
        st.subheader("System Status")
        if predictor.is_ready:
            st.success(predictor.status_message)
        else:
            st.warning(predictor.status_message)

        st.caption(MEDICAL_DISCLAIMER)

    mode_label = "Live Inference (Keras Model)" if predictor.is_ready else "Preprocessing & QA Mode (No Model Loaded)"

    tab_single, tab_batch, tab_bench, tab_guide = st.tabs(
        [
            "🧪 Single Image Analyzer",
            "📂 Batch Screening & Report",
            "📊 Benchmarks & Ablation Lab",
            "📘 Architecture & Setup Guide",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Image Analyzer
    # ------------------------------------------------------------------
    with tab_single:
        col_up, col_demo = st.columns([3, 1])
        with col_up:
            uploaded = st.file_uploader(
                "Upload a histopathological image (JPG, PNG, TIF)",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            )
        with col_demo:
            st.write("")
            st.write("")
            use_demo = st.button("Load Synthetic Demo Patch", use_container_width=True)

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
            st.info(
                "Upload a lung/colon biopsy patch image above, or click **Load Synthetic Demo Patch** "
                "to test the full preprocessing pipeline and PDF report generator immediately."
            )
        else:
            prep = run_preprocessing_pipeline(
                image,
                gaussian_kernel=gaussian_kernel,
                clip_limit=clip_limit,
                tile_grid=(tile_grid_dim, tile_grid_dim),
            )
            metrics = compute_image_quality_metrics(prep.grayscale, prep.otsu)

            st.subheader(f"4-Stage Sequential Preprocessing — `{image_name}` (`{prep.backend}`)")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.image(prep.rgb, caption="1. Original RGB", use_container_width=True)
            c2.image(prep.grayscale, caption="2. Grayscale", use_container_width=True)
            c3.image(prep.blurred, caption=f"3. Gaussian ({gaussian_kernel}×{gaussian_kernel})", use_container_width=True)
            c4.image(prep.clahe, caption=f"4. CLAHE (clip={clip_limit})", use_container_width=True)
            c5.image(prep.otsu, caption=f"5. Otsu Mask (T={prep.otsu_threshold:.0f})", use_container_width=True)

            st.subheader("Corrected Image Quality Metrics (`float64`)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MSE (float64)", f"{metrics['MSE']:,.1f}")
            m2.metric("RMSE", f"{metrics['RMSE']:.2f}")
            m3.metric("PSNR (dB)", f"{metrics['PSNR']:.2f}")
            m4.metric("SSIM", f"{metrics['SSIM']:.4f}")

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

                    st.divider()
                    st.subheader("Model Prediction & Explainability")
                    p_left, p_right = st.columns([1.2, 1])
                    with p_left:
                        label = meta.get("label", pred.predicted_class)
                        category = meta.get("category", "Unknown")
                        risk = meta.get("risk", "Unknown")
                        st.markdown(
                            f"### Predicted: **{label}** (`{pred.predicted_class}`)\n"
                            f"- **Confidence:** `{pred.confidence * 100:.2f}%`\n"
                            f"- **Category:** `{category}` | **Risk Level:** `{risk}`\n"
                            f"- **Description:** {meta.get('description', '')}"
                        )
                        prob_df = (
                            pd.DataFrame(
                                [{"Class": k, "Probability": v} for k, v in pred.probabilities.items()]
                            )
                            .sort_values("Probability", ascending=False)
                            .set_index("Class")
                        )
                        st.bar_chart(prob_df)
                    with p_right:
                        if pred.gradcam_overlay is not None:
                            st.image(
                                pred.gradcam_overlay,
                                caption="Grad-CAM Attention Overlay",
                                use_container_width=True,
                            )
                        else:
                            st.info("Grad-CAM heatmap unavailable for this model architecture.")
            else:
                st.info(
                    "Live class predictions are disabled because `models/best_model.keras` is not loaded yet. "
                    "Train the model using `python -m src.train ...` (see the **Architecture & Setup Guide** tab) "
                    "and drop `best_model.keras` into `models/` to unlock real predictions + Grad-CAM."
                )

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                pdf_bytes = generate_pdf_report([record], mode_label=mode_label)
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"screening_report_{image_name}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with d2:
                csv_bytes = records_to_csv_bytes([record])
                st.download_button(
                    label="⬇️ Download CSV Metrics",
                    data=csv_bytes,
                    file_name=f"screening_metrics_{image_name}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # TAB 2: Batch Screening & Report
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Biopsy Screening")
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

            df_batch = pd.DataFrame(records)
            st.dataframe(df_batch, use_container_width=True)

            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "⬇️ Download Batch PDF Report",
                    data=generate_pdf_report(records, mode_label=mode_label),
                    file_name="batch_screening_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with b2:
                st.download_button(
                    "⬇️ Download Batch CSV",
                    data=records_to_csv_bytes(records),
                    file_name="batch_screening_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            st.info("Upload two or more images to run batch preprocessing, quality checks, and combined PDF/CSV export.")

    # ------------------------------------------------------------------
    # TAB 3: Benchmarks & Ablation Lab
    # ------------------------------------------------------------------
    with tab_bench:
        st.subheader("Backbone Model Comparison (Original Study — 5 Epochs Baseline)")
        df_backbone = pd.DataFrame(BACKBONE_BENCHMARK)
        st.dataframe(df_backbone, use_container_width=True)
        st.bar_chart(df_backbone.set_index("Model")[["Train Acc (%)", "Val Acc (%)"]])

        st.subheader("Component-Removal Ablation Study (EfficientNetB0)")
        df_ablation = pd.DataFrame(ABLATION_RESULTS)
        st.dataframe(df_ablation, use_container_width=True)
        st.bar_chart(df_ablation.set_index("Configuration")["Val Acc (%)"])

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            if ACCURACY_PLOT_PATH.exists():
                st.image(str(ACCURACY_PLOT_PATH), caption="Training & Validation Curves (EfficientNetB0)", use_container_width=True)
        with col_p2:
            if CONFUSION_MATRIX_PATH.exists():
                st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix — 5,000 Validation Images (97.84%)", use_container_width=True)

        summary = load_dataset_metrics_summary()
        if summary is not None:
            st.divider()
            st.subheader("Original `image_metrics.csv` Audit (25,000 Images)")
            st.warning(
                "Note on original CSV: MSE (`108.50`) and RMSE (`10.41`) suffered from a `uint8` "
                "subtraction wraparound bug in the original notebook (`np.mean((gray - enhanced) ** 2)`). "
                "Expected float64 MSE for `PSNR = 3.46 dB` is roughly **~29,360**. "
                "This new project computes all MSE/RMSE/PSNR values in `float64`."
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Rows", f"{summary['rows']:,}")
            a2.metric("Orig. Mean MSE (buggy uint8)", f"{summary['mean_mse']:.2f}")
            a3.metric("Orig. Mean PSNR (dB)", f"{summary['mean_psnr']:.2f}")
            a4.metric("Orig. Mean SSIM", f"{summary['mean_ssim']:.4f}")
            with st.expander("Preview first 15 rows of image_metrics.csv"):
                st.dataframe(summary["sample"], use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Architecture & Setup Guide
    # ------------------------------------------------------------------
    with tab_guide:
        st.subheader("Target Classes (LC25000 Dataset)")
        meta_rows = [
            {"Class ID": k, "Name": v["label"], "Organ": v["organ"], "Category": v["category"], "Risk": v["risk"]}
            for k, v in CLASS_METADATA.items()
        ]
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True)

        st.subheader("Key Bugs Fixed in This Upgraded Project")
        st.markdown(
            """
            1. **Float64 Image Quality Metrics** (`src/preprocess.py`): Fixes `uint8` underflow in MSE/RMSE.
            2. **Real Two-Stage Fine-Tuning** (`src/model_builder.py`, `src/train.py`): Trains head first, then actually unfreezes the top 30 backbone layers (keeping BatchNorm frozen) with `lr=1e-5`.
            3. **Proper Per-Backbone Preprocessing** (`src/model_builder.py`): Calls each Keras architecture's official `preprocess_input`.
            4. **Stratified 70/15/15 Split + Data Augmentation** (`src/train.py`): True unseen test set evaluation instead of random 80/20 split.
            5. **Ablation Study Code Added** (`src/ablation.py`): Reproducibly compares `rgb`, `grayscale`, `clahe`, and `otsu`.
            6. **Explainability (Grad-CAM)** (`src/gradcam.py`): Highlights regions influencing predictions.
            7. **Model Persistence & End-to-End UI** (`app.py`, `src/predict.py`, `src/report_generator.py`): Saves `.keras` weights and generates downloadable PDF/CSV reports.
            """
        )

        st.subheader("How to Train & Activate Live Inference")
        st.code(
            """# On Google Colab / Kaggle / Python 3.10–3.12 with GPU:
pip install -r requirements-train.txt

# 1) Full 2-stage training with stratified 70/15/15 split + saved model:
python -m src.train --data-dir /path/to/lung_colon_image_set --backbone EfficientNetB0 --mode otsu --preprocess-first

# 2) Run reproducible ablation study (RGB vs Grayscale vs CLAHE vs Otsu):
python -m src.ablation --data-dir /path/to/lung_colon_image_set --epochs 5

# 3) Copy outputs to local app folder:
#    models/best_model.keras
#    models/class_names.json

# 4) Launch this app locally:
streamlit run app.py""",
            language="bash",
        )
        st.error(MEDICAL_DISCLAIMER)


if __name__ == "__main__":
    main()
