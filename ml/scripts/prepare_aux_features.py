"""
Precompute Stage A purr/silence YAMNet windows and Noise Stress Test features once
using TensorFlow YAMNet, so PyTorch Stage B training runs cleanly without TF/Torch thread contention.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import librosa
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared_dsp import compute_canonical_dsp

CACHE = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\cache"
BASE = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\downloads"
sys.path.insert(0, os.path.join(BASE, "yamnet_src"))

import params as yamnet_params
import yamnet as yamnet_model

df = pd.read_csv(os.path.join(CACHE, "metadata.csv"))
npz = np.load(os.path.join(CACHE, "features.npz"))
drop_names = {"Cat purring.ogg", "Whiskers' purr edit.ogg", "Meow normalized.opus"}
keep_mask = (~df["filename"].isin(drop_names)).to_numpy().copy()
keep_mask = keep_mask & ~((df["filename"] == "Gruñido gato (Chacha).ogg") & (df["stage_a_label"] == "hiss")).to_numpy()
df = df[keep_mask].reset_index(drop=True)
em_mean = npz["em_mean"][keep_mask]
em_std = npz["em_std"][keep_mask]
em_max = npz["em_max"][keep_mask]
dsp = np.load(os.path.join(CACHE, "canonical_dsp.npy"))

ym_params = yamnet_params.Params()
ym = yamnet_model.yamnet_frames_model(ym_params)
ym.load_weights(os.path.join(BASE, "yamnet.h5"))

# 1. Purr windows for Stage A train split + Silence room-tone samples
purr_rows = df[df["stage_a_label"] == "purr"]
pw_em, pw_dsp, pw_files = [], [], []
for _, row in purr_rows.iterrows():
    if row["dur_s"] >= 3.2:
        yv, _ = librosa.load(row["path"], sr=16000, mono=True, duration=15.0)
        win_len = int(1.6 * 16000)
        for s in range(0, len(yv) - win_len + 1, win_len):
            seg = yv[s : s + win_len].astype(np.float32)
            if float(np.sqrt(np.mean(seg**2))) < 0.002:
                continue
            _, emb_t, _ = ym(seg)
            enp = emb_t.numpy()
            pw_em.append(np.concatenate([enp.mean(0), enp.std(0) if len(enp) > 1 else np.zeros(1024, dtype=np.float32), enp.max(0)]))
            pw_dsp.append(compute_canonical_dsp(seg, 16000))
            pw_files.append(row["filename"])

rng = np.random.default_rng(100)
sil_em, sil_dsp = [], []
for _ in range(65):
    amp = float(10 ** rng.uniform(-3.6, -2.7))
    sil = rng.normal(0.0, amp, size=int(1.6 * 16000)).astype(np.float32)
    _, emb_t, _ = ym(sil)
    enp = emb_t.numpy()
    sil_em.append(np.concatenate([enp.mean(0), enp.std(0) if len(enp) > 1 else np.zeros(1024, dtype=np.float32), enp.max(0)]))
    sil_dsp.append(compute_canonical_dsp(sil, 16000))

np.savez_compressed(
    os.path.join(CACHE, "aux_stage_a.npz"),
    pw_em=np.stack(pw_em).astype(np.float32),
    pw_dsp=np.stack(pw_dsp).astype(np.float32),
    pw_files=np.array(pw_files),
    sil_em=np.stack(sil_em).astype(np.float32),
    sil_dsp=np.stack(sil_dsp).astype(np.float32),
)
print("Saved aux_stage_a.npz!")

# 2. Noise stress test features on the 4 unseen CatMeows test cats at SNR 15, 10, 5 dB
TEST_CATS = {"cm_WHO01", "cm_BAC01", "cm_MAT01", "cm_MIN01"}
cm_test = df[(df["source"] == "catmeows") & (df["cat_id"].isin(TEST_CATS))].reset_index(drop=True)
noise_paths = df[df["stage_a_label"] == "background_noise"]["path"].tolist()[:20]
noise_waves = [librosa.load(p, sr=16000, mono=True, duration=4.0)[0] for p in noise_paths]

stress_out = {}
for snr_db in [15, 10, 5]:
    nem, ndsp, nmel = [], [], []
    for k, row in cm_test.iterrows():
        yw, _ = librosa.load(row["path"], sr=16000, mono=True, duration=5.0)
        nw = noise_waves[k % len(noise_waves)]
        if len(nw) < len(yw):
            nw = np.tile(nw, int(np.ceil(len(yw) / len(nw))))[: len(yw)]
        else:
            nw = nw[: len(yw)]
        sig_rms = np.sqrt(np.mean(yw**2)) + 1e-8
        n_rms = np.sqrt(np.mean(nw**2)) + 1e-8
        scale = sig_rms / (n_rms * (10 ** (snr_db / 20.0)))
        ymix = (yw + nw * scale).astype(np.float32)
        _, emb_m, lmel_m = ym(ymix)
        enp = emb_m.numpy()
        nem.append(np.concatenate([enp.mean(0), enp.std(0) if len(enp) > 1 else np.zeros(1024, dtype=np.float32), enp.max(0)]))
        ndsp.append(compute_canonical_dsp(ymix, 16000))
        lm_np = lmel_m.numpy()
        if lm_np.shape[0] >= 192:
            nmel.append(lm_np[:192])
        else:
            nmel.append(np.pad(lm_np, ((0, 192 - lm_np.shape[0]), (0, 0)), constant_values=float(np.min(lm_np))))
    stress_out[f"snr{snr_db}_em"] = np.stack(nem).astype(np.float32)
    stress_out[f"snr{snr_db}_dsp"] = np.stack(ndsp).astype(np.float32)
    stress_out[f"snr{snr_db}_mel"] = np.stack(nmel).astype(np.float16)

np.savez_compressed(os.path.join(CACHE, "noise_stress_cache.npz"), **stress_out)
print("Saved noise_stress_cache.npz!")
