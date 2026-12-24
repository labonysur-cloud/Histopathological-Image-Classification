# Zero-Cost Deployment Guide (GitHub + Cloudflare Pages + Hugging Face Hub + ONNX Runtime Web)

This project runs **100% client-side AI inference** in the visitor's browser — **$0/month**, no cold sleep, and no server GPU required.

```text
GitHub Repository         -> Source code, notebook, benchmark results & web/ app
Hugging Face Model Repo   -> model_fp16.onnx, gradcam_head.bin, model_meta.json
Cloudflare Pages          -> Static React + ONNX Runtime Web frontend (global CDN)
Visitor's Browser (WASM)  -> Fine-tuned ResNet50 inference + exact analytical Grad-CAM
```

---

## Step 1: Upload the Exported ONNX Model to Hugging Face (Free)

1. Go to [huggingface.co/new](https://huggingface.co/new) and create a **Model Repository** (not a Space!), e.g. `histopathology-resnet50-onnx` (Public).
2. Upload these files from your local `onnx_export/` folder:
   - `model_fp16.onnx` (recommended — ~50% smaller than FP32)
   - `gradcam_head.bin` (exact analytical Grad-CAM head weights)
   - `model_meta.json` (class names, tensor specs & validation diffs)
3. Your public base URL will be:
   ```text
   https://huggingface.co/<your-username>/histopathology-resnet50-onnx/resolve/main
   ```

> **Optional (faster upload via CLI):**
> ```bash
> pip install huggingface_hub
> huggingface-cli upload <your-username>/histopathology-resnet50-onnx onnx_export/ --include "model_fp16.onnx" --include "gradcam_head.bin" --include "model_meta.json"
> ```

---

## Step 2: Deploy the Web Frontend on Cloudflare Pages (Free)

1. Go to the [Cloudflare Dashboard](https://dash.cloudflare.com/) → **Workers & Pages** → **Create** → **Pages** → **Connect to Git**.
2. Select your GitHub repository: `labonysur-cloud/Histopathological-Image-Classification`.
3. Configure the build settings:
   - **Framework preset:** `Vite`
   - **Root directory:** `web`
   - **Build command:** `npm run build`
   - **Build output directory:** `dist`
4. Add this **Environment Variable**:
   - **Name:** `VITE_MODEL_BASE_URL`
   - **Value:** `https://huggingface.co/<your-username>/histopathology-resnet50-onnx/resolve/main`
5. Click **Save and Deploy**.

Cloudflare Pages builds the static site and gives you a permanent HTTPS URL:
`https://<your-project>.pages.dev`

---

## Step 3: Local Testing Before Deploying

To test the ONNX model locally inside the React app:
```powershell
New-Item -ItemType Directory -Force -Path web\public\model | Out-Null
Copy-Item onnx_export\model_fp16.onnx, onnx_export\gradcam_head.bin, onnx_export\model_meta.json web\public\model\
cd web
npm run dev
```
Then open `http://localhost:5173`, click **Load AI Model**, upload any histopathology tile, and click **Run Prediction + Grad-CAM**.
