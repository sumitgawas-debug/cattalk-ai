# CatTalk AI — Model Card & Empirical Benchmark Report

**Generated:** `2026-12-08` · **Random Seed:** `42` · **Evaluation Standard:** Strict Cat-Disjoint & Recording-Disjoint Splits

---

## 1. Stage A — Acoustic Event & Validated Sound Gatekeeper (`cattalk_stage_a.onnx`)

- **Architecture:** Frozen YAMNet (`1024`-dim MobileNetV1 embeddings pooled `mean + std + max` = `3072`) fused with `46` canonical browser-parity bioacoustic DSP features (`3118`-dim input), standardized and classified via balanced regularized Logistic Regression (`87.8 KB` ONNX; numerical parity `7.64e-14` vs scikit-learn).
- **Backbone:** YAMNet (`yamnet_core.onnx`, `14.94 MB` ONNX, Apache 2.0, numerical parity `2.50e-06` scores / `6.02e-06` embeddings vs TensorFlow `yamnet.h5`).
- **Recording-Disjoint Split:** `723` training clips (+ non-overlapping subwindows strictly within training purrs + `45` room-tone silence windows); **`267` held-out test clips + `20` silence test windows (`287` total)**:
  - `meow`: `117` (4 unseen CatMeows cats + ESC-50 fold + Wikimedia)
  - `purr`: `7` independent source recordings
  - `human_speech`: `69` held-out speakers (Google Speech Commands v0.02)
  - `background_noise`: `74` held-out sources across 49 ESC-50 categories
  - `silence`: `20` room-floor windows

### Stage A Measured Performance (Held-Out Recording-Disjoint Test)
| Model | Accuracy | Balanced Accuracy | Macro F1 | ECE |
|---|---|---|---|---|
| Zero-Shot YAMNet Baseline (4 non-silence classes) | `0.7790` | — | `0.8399` | — |
| **CatTalk Stage A Fusion (5 classes)** | **`0.9756`** | **`0.9851`** | **`0.9846`** | **`0.0104`** |

**Per-Class Stage A Metrics (`n=287`):**
- `meow`: Precision `0.9741`, Recall `0.9658`, F1 `0.9700` (`113/117`)
- `purr`: Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`7/7`)
- `human_speech`: Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`69/69`)
- `background_noise`: Precision `0.9467`, Recall `0.9595`, F1 `0.9530` (`71/74`)
- `silence`: Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`20/20`)

### Supported vs Experimental vs Unavailable Categories
- **Validated & Active:** `meow`, `purr`, `human_speech`, `background_noise`, `silence`, `other_vocalization` (fallback when feline signal lacks subtype margin), `unknown_sound` (OOD threshold).
- **Experimental AudioSet Probe Only (Insufficient Independent Test Counts):** `yowl` (`n=4` probe clips), `growl` (`n=2`), `hiss` (`n=1` — note `Cat hissing - Zabuhailo.wav` scored `0.009` on AudioSet Hiss, confirming hiss cannot be claimed as validated).
- **Unavailable Until Validated / Owner-Trained:** `mew`, `trill`, `chirp`, `chatter`. (AudioSet `"Chirp, tweet"` reflects birds and `"Chatter"` reflects human crowds, so they are intentionally disabled in the baseline classifier and unlocked only through owner-confirmed personal recordings.)

---

## 2. Stage B — CatMeows 3-Context Architecture Benchmark (`cattalk_stage_b_context.onnx`)

- **Dataset:** CatMeows v1.0.2 (`440` meows across `21` individual cats: Maine Coon & European Shorthair; contexts: `brushing`, `isolation`, `waiting_for_food`).
- **Split Integrity:**
  - **5-Fold Cat-Disjoint Cross-Validation (`StratifiedGroupKFold`):** `17` cats (`n=336`).
  - **Held-Out Completely Unseen Cats:** `4` cats (`cm_BAC01`, `cm_MAT01`, `cm_MIN01`, `cm_WHO01`, `n=104`: `41` isolation, `32` brushing, `31` waiting for food). Zero cat or session overlap.

### 5-Architecture Comparison
| Architecture | Params | CV Accuracy (17 cats) | CV BalAcc | CV Macro F1 | Unseen Test Acc (4 cats) | Unseen BalAcc | Unseen Macro F1 | Test ECE |
|---|---|---|---|---|---|---|---|---|
| 1. Canonical Bioacoustic DSP + Logistic | `141` | `0.5238` | `0.4816` | `0.4775` | `0.5673` | `0.5451` | `0.5398` | `0.1915` |
| 2. Frozen YAMNet Embeddings + Logistic | `9,219` | `0.4435` | `0.4255` | `0.4166` | `0.4423` | `0.4398` | `0.4392` | `0.2395` |
| 3. 2D Log-Mel CNN | `38,699` | `0.5536` | `0.5272` | `0.5051` | `0.5096` | `0.4866` | `0.4663` | `0.1124` |
| **4. Log-Mel CRNN (Conv2D + BiGRU + Attn)** | **`39,340`** | **`0.5863`** | **`0.5259`** | **`0.5154`** | **`0.5673`** | **`0.5661`** | **`0.5637`** | **`0.1918`** |
| 5. YAMNet + DSP Fusion MLP | `307,155` | `0.5387` | `0.4834` | `0.4792` | `0.4808` | `0.4582` | `0.4533` | `0.3638` |

- **Selected Architecture:** `4_LogMel_CRNN_BiGRU` (`163.2 KB` ONNX; ONNX/PyTorch parity `7.45e-08`).
- **Why CRNN Won:** Temporal prosody ($F_0$ intonation rise/fall and spectrogram temporal envelope) outperforms static pooled AudioSet embeddings on cross-cat behavioral contexts, consistent with Schötz (2019) and Ntalampiras et al. (2019).
- **Scientific Context on ~56–59% Accuracy:** Peer-reviewed study PMC7765146 showed human listeners also achieve ~40–55% accuracy on isolated meows without visual/routine context. CatTalk AI therefore uses abstention thresholds and owner-confirmed personalization (`Stage D`) rather than claiming high accuracy across arbitrary contexts.

---

## 3. Household Noise Stress Test (Unseen Cats + Real ESC-50 Background)

| Signal-to-Noise Ratio | Stage A Meow Recall | Stage B CRNN Accuracy | Stage B CRNN Macro F1 |
|---|---|---|---|
| Clean baseline | `0.9658` | `0.5673` | `0.5637` |
| `15 dB` SNR | `0.9231` | `0.3942` | `0.3676` |
| `10 dB` SNR | `0.8558` | `0.3942` | `0.3561` |
| `5 dB` SNR | `0.7981` | `0.3846` | `0.3398` |

**Implication:** Even mild household noise degrades baseline context classification. CatTalk AI's Stage F Quality Gate explicitly warns on low SNR and abstains rather than returning confident guesses.

---

## 4. Breed & Personalization Limitations

- **No Scottish Fold Generalization Claim:** CatMeows contains Maine Coon and European Shorthair cats only; no public validated Scottish Fold vocalization dataset exists. Individual vocal personalization (`Stage D`) adapts locally over separate confirmed owner sessions.
- **No Veterinary Diagnosis:** Acoustic models never diagnose illness or pain; Scottish Fold osteochondrodysplasia monitoring uses owner-logged mobility and non-ear Feline Grimace observations.
