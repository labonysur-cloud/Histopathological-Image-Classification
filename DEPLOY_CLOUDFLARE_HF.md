# Zero-Cost Deployment Guide (GitHub + Cloudflare Workers + Hugging Face Hub + ONNX Runtime Web)

This project runs **100% client-side AI inference** in the visitor's browser — **\$0/month**, no cold sleep, and no server GPU required.

- **Live Production URL:** https://histopathological-image-classification.labonysur473.workers.dev
- **Public ONNX Model Repo:** https://huggingface.co/Labony/histopathology-resnet50-onnx
- **GitHub Repository:** https://github.com/labonysur-cloud/Histopathological-Image-Classification

```text
GitHub Repository         -> Source code, notebook, benchmark results & web/ app
Hugging Face Model Repo   -> model_fp16.onnx, gradcam_head.bin, model_meta.json
Cloudflare Workers        -> Static React + ONNX Runtime Web assets (global CDN)
Visitor's Browser (WASM)  -> Fine-tuned ResNet50 inference + exact analytical Grad-CAM
```

---

## Step 1: Upload Exported ONNX Artifacts to Hugging Face (Free)

Create a public **Model Repository** (e.g. `Labony/histopathology-resnet50-onnx`) and upload these 3 files from `onnx_export/`:
- `model_fp16.onnx` (`46.90 MB`)
- `gradcam_head.bin` (`2.01 MB`)
- `model_meta.json`

Using the `hf` CLI (from `huggingface_hub`):
```powershell
hf auth login
hf upload Labony/histopathology-resnet50-onnx onnx_export --include "model_fp16.onnx" --include "gradcam_head.bin" --include "model_meta.json"
```

Public model base URL:
```text
https://huggingface.co/Labony/histopathology-resnet50-onnx/resolve/main
```

---

## Step 2: Deploy Static Assets on Cloudflare Workers (Free)

1. Go to [dash.cloudflare.com](https://dash.cloudflare.com/) → **Build** → **Compute** → **Workers & Pages** → **Create** → connect your GitHub repo.
2. Configure the build settings:
   - **Project name:** `histopathological-image-classification`
   - **Build command:** `npm run build`
   - **Deploy command:** `npx wrangler deploy --assets=dist --compatibility-date=2025-12-01 --name=histopathological-image-classification`
   - **Advanced settings → Path:** `web`
3. Add **Environment variable** (not encrypted):
   - **Variable name:** `VITE_MODEL_BASE_URL`
   - **Variable value:** `https://huggingface.co/Labony/histopathology-resnet50-onnx/resolve/main`
4. Click **Deploy**.

Every future push to `main` automatically triggers a rebuild and redeploy.

---

## Step 3: Local Testing

```powershell
cd web
npm install
# Option A: Use the hosted Hugging Face model
$env:VITE_MODEL_BASE_URL="https://huggingface.co/Labony/histopathology-resnet50-onnx/resolve/main"
npm run dev
```
