# Trained Models Directory

Place your trained model files here to enable **live CNN inference & Grad-CAM heatmaps** in `app.py`:

- `best_model.keras` — saved automatically by `python -m src.train ...`
- `class_names.json` — saved automatically by `python -m src.train ...`

When these files are absent (or TensorFlow is not installed), `app.py` automatically runs in **Preprocessing & Quality Analysis Mode** without errors.
