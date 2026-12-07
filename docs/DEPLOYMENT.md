# CatTalk AI — Deployment, Offline PWA & Reproduction Guide

## 1. Local Development

### Prerequisites
- Node.js `>= 22.18` (`v24.16.0` verified)
- Python `3.12` (for reproducible ML dataset download, training, and ONNX export)

### Setup & Run
```bash
npm ci
npm run sync:ort
npm run dev
```
Open the local URL in Chrome or Safari. For mobile Safari microphone/camera testing on LAN, expose via HTTPS (browsers restrict `getUserMedia` to HTTPS or `localhost`).

---

## 2. Production Build & Preview
```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run preview
```

---

## 3. Reproducible Model Download, Training & ONNX Export

The pre-exported ONNX binaries (`yamnet_core.onnx`, `cattalk_stage_a.onnx`, `cattalk_stage_b_context.onnx`), Mel matrix, class map, and checksum manifest are already committed in `public/models/`.

To re-run training and export from scratch:
```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r ml/requirements.txt
python ml/scripts/train_and_benchmark.py
python ml/scripts/export_onnx.py
pytest ml/tests/test_ml_pipeline.py -v
```

---

## 4. iPhone Safari PWA Installation & Offline Setup

1. Open the deployed HTTPS CatTalk AI URL in **iPhone Safari**.
2. Tap the **Share** button (square with upward arrow) in the bottom toolbar.
3. Scroll and tap **Add to Home Screen** → **Add**.
4. Open **CatTalk AI** from your Home Screen (launches in standalone mode with full safe-area insets).
5. On initial launch while online, allow the Service Worker (`public/sw.js`) and ONNX Runtime to download and cache `/models/*.onnx` and `/ort/*.wasm` (~15 MB total).
6. Once cached, the following work **100% offline**:
   - Microphone recording & DSP acoustic analysis
   - Stage A & Stage B feline vocalization/context classification
   - Personalized similarity matching & prototype retraining
   - Conversation log, Behavioral Memory, Scottish Fold Wellbeing log, Profile & Photo storage
   - Licensed WAV & Web Audio gentle cue playback
7. **Requires internet (if not yet cached):** Initial page/model fetch, and optional Camera COCO-SSD object detector weights downloaded on first Camera Mode enablement.

---

## 5. Standalone Cloudflare Pages Deployment (`cattalk-ai.pages.dev`)

This repository deploys cleanly as an independent Cloudflare Pages project (`wrangler.jsonc` + `functions/api/health.ts` + `public/_headers`) with its own `https://cattalk-ai.pages.dev` origin:
- Static SPA assets (`dist/`) and SPA routes are served directly at the edge (`public/_headers` enforces strict Content-Security-Policy with `'wasm-unsafe-eval'`, `Permissions-Policy`, and immutable caching for `/models/*` and `/ort/*`).
- `/api/health` is handled by `functions/api/health.ts`.
- Deploy locally via:
  ```bash
  npm run build
  npx wrangler pages deploy dist --project-name=cattalk-ai --branch=main
  ```
- **Hosting cost:** $0/month on Cloudflare Pages Free plan (unlimited static asset bandwidth; `/api/health` is only hit for explicit health probes).
