# CatTalk AI — Understand her world. Speak her way.

A personalized, offline-first, two-way feline bioacoustic and behavioral communication Progressive Web Application tailored for a **female Scottish Fold cat**, built with local browser ONNX inference, digital signal processing, owner-guided individual adaptation, and veterinary-grounded breed wellbeing intelligence.

> **Scientific Honesty Statement:** CatTalk AI does **not** perform literal feline-to-human translation or diagnose medical conditions from audio. Interpretations combine validated acoustic models, individual cat similarity learning, household behavioral memory, and explicit uncertainty/abstention rules.

---

## Key Features

- **Personal Scottish Fold Profile & Behavioral Memory:** Preconfigured for a female Scottish Fold indoor household cat; supports portrait photo upload, editable age/weight/spayed status/health notes, feeding/sleep/play schedule memory, and full JSON export or permanent local wipe.
- **Multi-Stage Local ONNX Acoustic Pipeline (`onnxruntime-web`):**
  - **Stage A Gatekeeper (`yamnet_core.onnx` + `cattalk_stage_a.onnx`):** Separates feline vocalizations (`meow`, `purr`) from `human_speech`, `background_noise`, and `silence` (`0.9846` Macro F1, `0.0104` ECE on recording-disjoint held-out test set). Unvalidated subtypes (`mew`, `trill`, `chirp`, `chatter`) remain disabled until learned personally.
  - **Stage B Context Estimator (`cattalk_stage_b_context.onnx`):** `LogMel CRNN + BiGRU + Attention` selected from 5 experimentally benchmarked architectures across strictly **cat-disjoint** splits on `CatMeows` (`0.5637` Macro F1 across 4 unseen test cats).
  - **Stage C–F Multimodal & Abstention Layer:** Integrates owner-confirmed personal embedding centroids (`Stage D` with Leave-One-Session-Out evaluation, rollback, and reset), routine memory (`Stage E`), and quality/confidence abstention (`Stage F`).
- **Advanced Bioacoustic Telemetry:** Client-side 16 kHz normalization, adaptive event segmentation, SNR estimation, 64-band Log-Mel spectrogram visualization, YIN $F_0$ pitch contours, MFCCs, and 20–55 Hz purr envelope modulation.
- **Talk to Her & Bimodal Cue Engine:** Maps natural messages to safe non-distress cues (Public Domain purr / CC0 greeting WAVs, Web Audio gentle synthesized trills/chirps, or owner-approved recordings) paired with slow-blink and hand-cue guidance per peer-reviewed literature (`PMC7536207`, `PMC10177025`). Manual playback only, conservative volume, cooldown, and microphone echo-loop suppression.
- **Learn Her Language & Optional Local Camera Framing:** Guided non-distress training center plus lazy-loaded local Apache-2.0 COCO-SSD framing detector and Scottish Fold-adapted observation checklist (excludes folded ears from distress scoring).
- **Scottish Fold Wellbeing Intelligence:** Tracks observable mobility and comfort signs related to *TRPV4* Scottish Fold osteochondrodysplasia (SFOCD), with non-ear Feline Grimace Scale scoring and top-level emergency triage alerts.
- **iPhone Safari & Offline-First PWA:** Safe-area layout, self-hosted WASM + ONNX binaries cached in Service Worker + IndexedDB (`Dexie`), zero paid API dependencies.

---

## Repository Structure

```text
├── src/
│   ├── audio/          # 16 kHz DSP, Cooley-Tukey FFT, Web Audio cue engine, iOS-safe mic recorder
│   ├── ml/             # ONNX Runtime Web loader, 6-stage pipeline, personal prototype learner
│   ├── data/           # Scientific source registry, behavioral vocabulary, SFOCD wellbeing logic
│   ├── db/             # Dexie IndexedDB schema, Zod validation, JSON export & wipe
│   ├── components/     # ResultCard, AcousticTelemetryPanel, CameraObserver
│   └── pages/          # Home, Conversation, Learn, Insights, Profile
├── public/
│   ├── models/         # Exported ONNX models, Mel filterbank, class map, checksum manifest
│   ├── cues/           # Verified Public Domain / CC0 gentle iOS-compatible WAV cues
│   ├── ort/            # Self-hosted ONNX Runtime Web WASM binaries (offline PWA)
│   ├── icons/ & assets/# App icons & default Scottish Fold portrait
│   ├── manifest.webmanifest
│   ├── sw.js           # Offline Service Worker
│   └── _headers        # CSP, Permissions-Policy, immutable model cache headers
├── ml/
│   ├── scripts/        # Reproducible feature extraction, 5-arch benchmark, ONNX export
│   ├── reports/        # Measured benchmark_results.json
│   └── tests/          # Pytest ONNX parity & split-leakage verification
├── worker/             # Cloudflare Workers Static Assets + /api/health entrypoint
├── e2e/                # Playwright mobile Safari/Chromium E2E suite
└── docs/               # SOURCE_REGISTRY.md, MODEL_CARD.md, THIRD_PARTY_LICENSES.md, DEPLOYMENT.md
```

---

## Quick Start & Verification

```bash
npm ci
npm run sync:ort
npm run typecheck
npm run lint
npm test
npm run build
npm run test:e2e
```

For full dataset provenance, model benchmark tables, iPhone installation steps, and Cloudflare Workers hosting details, see:
- [`docs/SOURCE_REGISTRY.md`](docs/SOURCE_REGISTRY.md)
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- [`docs/THIRD_PARTY_LICENSES.md`](docs/THIRD_PARTY_LICENSES.md)
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
