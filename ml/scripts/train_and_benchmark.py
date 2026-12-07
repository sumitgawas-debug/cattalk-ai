"""
CatTalk AI — Reproducible Stage A & Stage B Training, Architecture Comparison,
Calibration, Household Noise Stress Test, and Artifact Selection Pipeline.
Pure NumPy/Sklearn/PyTorch (zero TensorFlow thread contention).
"""
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

CACHE = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\cache"
REPO_ROOT = r"c:\Users\sumit\OneDrive\Desktop\elli speaking"
REPORT_DIR = os.path.join(REPO_ROOT, "ml", "reports")
ARTIFACT_DIR = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\trained_models"
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += float(np.sum(mask)) / len(y_true) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(ece, 4)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def loss_fn(t):
        t_val = max(0.25, min(5.0, float(t[0])))
        scaled = logits / t_val
        scaled -= np.max(scaled, axis=1, keepdims=True)
        exp = np.exp(scaled)
        p = exp / np.sum(exp, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-8, 1.0))))
    res = minimize(loss_fn, x0=[1.0], bounds=[(0.3, 4.0)], method="L-BFGS-B")
    return float(res.x[0])


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / temp
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class LogMelCNN(nn.Module):
    """Arch 3: Lightweight Depthwise-Separable 2D CNN on [B, 1, 192, 64] Log-Mel spectrograms."""
    def __init__(self, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.net(x.unsqueeze(1)))


class LogMelCRNN(nn.Module):
    """Arch 4: Conv2D + BiGRU + Attention Pooling over time for prosodic F0 trajectory modeling."""
    def __init__(self, n_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=(2, 4), padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Dropout2d(0.15),
        )
        self.gru = nn.GRU(48, 48, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(96, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, n_classes))

    def forward(self, x):
        h = self.conv(x.unsqueeze(1))
        h = h.mean(dim=3).transpose(1, 2)
        out, _ = self.gru(h)
        w = torch.softmax(self.attn(out), dim=1)
        pooled = torch.sum(out * w, dim=1)
        return self.head(pooled)


class DualBranchFusionMLP(nn.Module):
    """Arch 5: Residual Gated Fusion of Frozen YAMNet Embeddings (3072) + Canonical DSP (46)."""
    def __init__(self, emb_dim=3072, dsp_dim=46, n_classes=3):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.Linear(emb_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.45),
        )
        self.dsp_proj = nn.Sequential(
            nn.Linear(dsp_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.fuse = nn.Sequential(
            nn.Linear(96 + 48, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, n_classes),
        )

    def forward(self, x_emb, x_dsp):
        return self.fuse(torch.cat([self.emb_proj(x_emb), self.dsp_proj(x_dsp)], dim=1))


def train_torch_classifier(model_fn, train_data, val_data, epochs=35, lr=1e-3, weight_decay=2e-2, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn()
    y_tr_local = train_data[-1]
    counts = np.bincount(y_tr_local, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    t_tensors = [torch.tensor(a) for a in train_data]
    n_samples = len(y_tr_local)
    batch_size = 32
    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            inputs = [t[idx] for t in t_tensors[:-1]]
            yb = t_tensors[-1][idx]
            opt.zero_grad()
            loss = criterion(model(*inputs), yb)
            loss.backward()
            opt.step()
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                *v_in, v_y = [torch.tensor(a) for a in val_data]
                v_loss = float(nn.CrossEntropyLoss(weight=weights)(model(*v_in), v_y))
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def eval_torch_logits(model, inputs):
    model.eval()
    with torch.no_grad():
        return model(*[torch.tensor(a) for a in inputs]).numpy()


def main():
    df = pd.read_csv(os.path.join(CACHE, "metadata.csv"))
    npz = np.load(os.path.join(CACHE, "features.npz"))
    aux = np.load(os.path.join(CACHE, "aux_stage_a.npz"))
    stress = np.load(os.path.join(CACHE, "noise_stress_cache.npz"))

    drop_names = {"Cat purring.ogg", "Whiskers' purr edit.ogg", "Meow normalized.opus"}
    keep_mask = (~df["filename"].isin(drop_names)).to_numpy().copy()
    keep_mask = keep_mask & ~((df["filename"] == "Gruñido gato (Chacha).ogg") & (df["stage_a_label"] == "hiss")).to_numpy()
    df = df[keep_mask].reset_index(drop=True)

    em_mean = npz["em_mean"][keep_mask]
    em_std = npz["em_std"][keep_mask]
    em_max = npz["em_max"][keep_mask]
    log_mel = npz["log_mel"][keep_mask].astype(np.float32)
    dsp = np.load(os.path.join(CACHE, "canonical_dsp.npy"))

    print(f"After deduplication: {len(df)} records")

    # ---------------- STAGE A ----------------
    STAGE_A_CLASSES = ["meow", "purr", "human_speech", "background_noise", "silence"]
    lbl_to_id = {c: i for i, c in enumerate(STAGE_A_CLASSES)}
    sa_df = df[df["stage_a_label"].isin(["meow", "purr", "human_speech", "background_noise"])].copy()

    TEST_CATS = {"cm_WHO01", "cm_BAC01", "cm_MAT01", "cm_MIN01"}
    train_indices, test_indices = [], []
    for idx, row in sa_df.iterrows():
        lbl = row["stage_a_label"]
        src = row["source"]
        if src == "catmeows":
            (test_indices if row["cat_id"] in TEST_CATS else train_indices).append(idx)
        elif src == "esc50" or lbl == "background_noise":
            bg_hash = sum(ord(c) for c in str(row["cat_id"])) % 4
            (test_indices if bg_hash == 0 else train_indices).append(idx)
        elif lbl == "human_speech":
            spk_hash = sum(ord(c) for c in str(row["cat_id"])) % 4
            (test_indices if spk_hash == 0 else train_indices).append(idx)
        elif lbl == "purr":
            h = sum(ord(c) for c in str(row["filename"])) % 3
            (test_indices if h == 0 else train_indices).append(idx)
        else:
            train_indices.append(idx)

    purr_test = [i for i in test_indices if sa_df.loc[i, "stage_a_label"] == "purr"]
    purr_train = [i for i in train_indices if sa_df.loc[i, "stage_a_label"] == "purr"]
    if len(purr_test) < 4:
        for m_idx in purr_train[: 4 - len(purr_test)]:
            train_indices.remove(m_idx)
            test_indices.append(m_idx)

    train_purr_files = set(sa_df.loc[[i for i in train_indices if sa_df.loc[i, "stage_a_label"] == "purr"], "filename"].tolist())

    Xa_emb_tr, Xa_dsp_tr, ya_tr = [], [], []
    for idx in train_indices:
        Xa_emb_tr.append(np.concatenate([em_mean[idx], em_std[idx], em_max[idx]]))
        Xa_dsp_tr.append(dsp[idx])
        ya_tr.append(lbl_to_id[sa_df.loc[idx, "stage_a_label"]])
    # Add purr subwindows strictly from train purr recordings
    for k, fn in enumerate(aux["pw_files"]):
        if str(fn) in train_purr_files:
            Xa_emb_tr.append(aux["pw_em"][k])
            Xa_dsp_tr.append(aux["pw_dsp"][k])
            ya_tr.append(lbl_to_id["purr"])
    # Add 45 train silence samples
    for k in range(45):
        Xa_emb_tr.append(aux["sil_em"][k])
        Xa_dsp_tr.append(aux["sil_dsp"][k])
        ya_tr.append(lbl_to_id["silence"])

    Xa_emb_te, Xa_dsp_te, ya_te = [], [], []
    for idx in test_indices:
        Xa_emb_te.append(np.concatenate([em_mean[idx], em_std[idx], em_max[idx]]))
        Xa_dsp_te.append(dsp[idx])
        ya_te.append(lbl_to_id[sa_df.loc[idx, "stage_a_label"]])
    # Add 20 held-out silence samples
    for k in range(45, 65):
        Xa_emb_te.append(aux["sil_em"][k])
        Xa_dsp_te.append(aux["sil_dsp"][k])
        ya_te.append(lbl_to_id["silence"])

    scaler_a = StandardScaler()
    Xa_tr = scaler_a.fit_transform(np.hstack([np.stack(Xa_emb_tr), np.stack(Xa_dsp_tr)]))
    Xa_te = scaler_a.transform(np.hstack([np.stack(Xa_emb_te), np.stack(Xa_dsp_te)]))
    ya_tr_np = np.array(ya_tr, dtype=np.int64)
    ya_te_np = np.array(ya_te, dtype=np.int64)

    clf_a = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=SEED)
    clf_a.fit(Xa_tr, ya_tr_np)
    probs_a_te = softmax(Xa_te @ clf_a.coef_.T + clf_a.intercept_)
    preds_a_te = np.argmax(probs_a_te, axis=1)

    zs_preds = []
    for idx in test_indices:
        r = sa_df.loc[idx]
        scores_map = {0: max(r["yamnet_meow"], r["yamnet_cat"] * 0.8), 1: r["yamnet_purr"], 2: r["yamnet_speech"], 3: 0.15}
        zs_preds.append(max(scores_map, key=scores_map.get))

    sa_acc = accuracy_score(ya_te_np, preds_a_te)
    sa_bacc = balanced_accuracy_score(ya_te_np, preds_a_te)
    sa_mf1 = f1_score(ya_te_np, preds_a_te, average="macro")
    sa_ece = expected_calibration_error(probs_a_te, ya_te_np)
    sa_cm = confusion_matrix(ya_te_np, preds_a_te, labels=list(range(5)))
    sa_rep = classification_report(ya_te_np, preds_a_te, labels=list(range(5)), target_names=STAGE_A_CLASSES, output_dict=True)
    zs_acc = accuracy_score(ya_te_np[: len(test_indices)], zs_preds)
    zs_mf1 = f1_score(ya_te_np[: len(test_indices)], zs_preds, labels=[0, 1, 2, 3], average="macro")

    print(f"\nStage A Zero-Shot YAMNet (4 non-sil classes): acc={zs_acc:.4f}, macro_f1={zs_mf1:.4f}")
    print(f"Stage A Calibrated Fusion (5 classes): acc={sa_acc:.4f}, bacc={sa_bacc:.4f}, macro_f1={sa_mf1:.4f}, ECE={sa_ece:.4f}")
    print("Stage A Confusion Matrix:\n", sa_cm)

    probe_summary = []
    for idx, r in df[df["stage_a_label"].isin(["yowl", "growl", "hiss"])].iterrows():
        x_p = scaler_a.transform(np.hstack([em_mean[idx], em_std[idx], em_max[idx], dsp[idx]])[None, :])
        p_p = softmax(x_p @ clf_a.coef_.T + clf_a.intercept_)[0]
        probe_summary.append({
            "filename": r["filename"],
            "true_probe_label": r["stage_a_label"],
            "stage_a_pred": STAGE_A_CLASSES[int(np.argmax(p_p))],
            "stage_a_meow_prob": round(float(p_p[0]), 3),
            "yamnet_cat": round(float(r["yamnet_cat"]), 3),
            "yamnet_yowl": round(float(r["yamnet_yowl"]), 3),
            "yamnet_growl": round(float(r["yamnet_growl"]), 3),
            "yamnet_hiss": round(float(r["yamnet_hiss"]), 3),
        })

    np.savez(
        os.path.join(ARTIFACT_DIR, "stage_a_weights.npz"),
        mean=scaler_a.mean_.astype(np.float32),
        scale=scaler_a.scale_.astype(np.float32),
        coef=clf_a.coef_.astype(np.float32),
        intercept=clf_a.intercept_.astype(np.float32),
        classes=np.array(STAGE_A_CLASSES),
    )

    # ---------------- STAGE B ----------------
    print("\n================== STAGE B: 5-ARCHITECTURE COMPARISON ==================")
    STAGE_B_CLASSES = ["brushing", "isolation", "waiting_for_food"]
    sb_lbl_to_id = {c: i for i, c in enumerate(STAGE_B_CLASSES)}
    cm_mask = (df["source"] == "catmeows").to_numpy()
    cm_df = df[cm_mask].copy().reset_index(drop=True)
    cm_em = np.hstack([em_mean[cm_mask], em_std[cm_mask], em_max[cm_mask]]).astype(np.float32)
    cm_dsp = dsp[cm_mask].astype(np.float32)
    cm_mel = log_mel[cm_mask].astype(np.float32)
    cm_y = np.array([sb_lbl_to_id[c] for c in cm_df["stage_b_label"]], dtype=np.int64)
    cm_cats = cm_df["cat_id"].to_numpy()

    is_test_cat = cm_df["cat_id"].isin(TEST_CATS).to_numpy()
    tr_idx = np.where(~is_test_cat)[0]
    te_idx = np.where(is_test_cat)[0]
    assert set(cm_cats[tr_idx]).isdisjoint(set(cm_cats[te_idx]))

    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_splits = list(sgkf.split(cm_em[tr_idx], cm_y[tr_idx], cm_cats[tr_idx]))
    arch_results = {}

    def record_metrics(name, cv_oof_logits, cv_y, te_logits, te_y, param_count):
        temp = fit_temperature(cv_oof_logits, cv_y)
        cv_probs = softmax(cv_oof_logits, temp)
        te_probs = softmax(te_logits, temp)
        cv_preds = np.argmax(cv_probs, axis=1)
        te_preds = np.argmax(te_probs, axis=1)
        keep = np.max(te_probs, axis=1) >= 0.50
        cov = float(np.mean(keep))
        abst_acc = float(accuracy_score(te_y[keep], te_preds[keep])) if np.any(keep) else 0.0
        res = {
            "architecture": name,
            "param_count": int(param_count),
            "cv_5fold_cat_disjoint": {
                "accuracy": round(float(accuracy_score(cv_y, cv_preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(cv_y, cv_preds)), 4),
                "macro_f1": round(float(f1_score(cv_y, cv_preds, average="macro")), 4),
                "ece": expected_calibration_error(cv_probs, cv_y),
            },
            "held_out_unseen_cats": {
                "accuracy": round(float(accuracy_score(te_y, te_preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(te_y, te_preds)), 4),
                "macro_f1": round(float(f1_score(te_y, te_preds, average="macro")), 4),
                "ece": expected_calibration_error(te_probs, te_y),
                "temperature": round(temp, 4),
                "confusion_matrix": confusion_matrix(te_y, te_preds).tolist(),
                "per_class": classification_report(te_y, te_preds, target_names=STAGE_B_CLASSES, output_dict=True),
                "selective_coverage_p50": round(cov, 4),
                "selective_accuracy_p50": round(abst_acc, 4),
            },
        }
        arch_results[name] = res
        print(
            f"[{name}]\n"
            f"  CV(17 cats):  acc={res['cv_5fold_cat_disjoint']['accuracy']:.4f} | bacc={res['cv_5fold_cat_disjoint']['balanced_accuracy']:.4f} | macroF1={res['cv_5fold_cat_disjoint']['macro_f1']:.4f}\n"
            f"  Test(4 cats): acc={res['held_out_unseen_cats']['accuracy']:.4f} | bacc={res['held_out_unseen_cats']['balanced_accuracy']:.4f} | macroF1={res['held_out_unseen_cats']['macro_f1']:.4f} | ECE={res['held_out_unseen_cats']['ece']:.4f} | abst@0.5 cov={cov:.2f} acc={abst_acc:.4f}",
            flush=True,
        )
        return temp

    # Arch 1
    oof1 = np.zeros((len(tr_idx), 3), dtype=np.float32)
    for f_tr, f_va in cv_splits:
        sc = StandardScaler().fit(cm_dsp[tr_idx[f_tr]])
        clf = LogisticRegression(C=0.2, max_iter=1500, class_weight="balanced", random_state=SEED).fit(sc.transform(cm_dsp[tr_idx[f_tr]]), cm_y[tr_idx[f_tr]])
        oof1[f_va] = sc.transform(cm_dsp[tr_idx[f_va]]) @ clf.coef_.T + clf.intercept_
    sc1 = StandardScaler().fit(cm_dsp[tr_idx])
    clf1 = LogisticRegression(C=0.2, max_iter=1500, class_weight="balanced", random_state=SEED).fit(sc1.transform(cm_dsp[tr_idx]), cm_y[tr_idx])
    te1 = sc1.transform(cm_dsp[te_idx]) @ clf1.coef_.T + clf1.intercept_
    t1 = record_metrics("1_DSP_LogisticRegression", oof1, cm_y[tr_idx], te1, cm_y[te_idx], clf1.coef_.size + clf1.intercept_.size)

    # Arch 2
    oof2 = np.zeros((len(tr_idx), 3), dtype=np.float32)
    for f_tr, f_va in cv_splits:
        sc = StandardScaler().fit(cm_em[tr_idx[f_tr]])
        clf = LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=SEED).fit(sc.transform(cm_em[tr_idx[f_tr]]), cm_y[tr_idx[f_tr]])
        oof2[f_va] = sc.transform(cm_em[tr_idx[f_va]]) @ clf.coef_.T + clf.intercept_
    sc2 = StandardScaler().fit(cm_em[tr_idx])
    clf2 = LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=SEED).fit(sc2.transform(cm_em[tr_idx]), cm_y[tr_idx])
    te2 = sc2.transform(cm_em[te_idx]) @ clf2.coef_.T + clf2.intercept_
    t2 = record_metrics("2_YAMNet_Embeddings_Linear", oof2, cm_y[tr_idx], te2, cm_y[te_idx], clf2.coef_.size + clf2.intercept_.size)

    mel_mean = float(np.mean(cm_mel[tr_idx]))
    mel_std = float(np.std(cm_mel[tr_idx])) + 1e-6
    cm_mel_norm = ((cm_mel - mel_mean) / mel_std).astype(np.float32)

    # Arch 3
    oof3 = np.zeros((len(tr_idx), 3), dtype=np.float32)
    for fold_i, (f_tr, f_va) in enumerate(cv_splits):
        m = train_torch_classifier(lambda: LogMelCNN(3), (cm_mel_norm[tr_idx[f_tr]], cm_y[tr_idx[f_tr]]), (cm_mel_norm[tr_idx[f_va]], cm_y[tr_idx[f_va]]), epochs=35, lr=1e-3, seed=SEED + fold_i)
        oof3[f_va] = eval_torch_logits(m, (cm_mel_norm[tr_idx[f_va]],))
    m3 = train_torch_classifier(lambda: LogMelCNN(3), (cm_mel_norm[tr_idx], cm_y[tr_idx]), None, epochs=32, lr=1e-3, seed=SEED)
    te3 = eval_torch_logits(m3, (cm_mel_norm[te_idx],))
    t3 = record_metrics("3_LogMel_2D_CNN", oof3, cm_y[tr_idx], te3, cm_y[te_idx], sum(p.numel() for p in m3.parameters()))

    # Arch 4
    oof4 = np.zeros((len(tr_idx), 3), dtype=np.float32)
    for fold_i, (f_tr, f_va) in enumerate(cv_splits):
        m = train_torch_classifier(lambda: LogMelCRNN(3), (cm_mel_norm[tr_idx[f_tr]], cm_y[tr_idx[f_tr]]), (cm_mel_norm[tr_idx[f_va]], cm_y[tr_idx[f_va]]), epochs=35, lr=1e-3, seed=SEED + fold_i)
        oof4[f_va] = eval_torch_logits(m, (cm_mel_norm[tr_idx[f_va]],))
    m4 = train_torch_classifier(lambda: LogMelCRNN(3), (cm_mel_norm[tr_idx], cm_y[tr_idx]), None, epochs=32, lr=1e-3, seed=SEED)
    te4 = eval_torch_logits(m4, (cm_mel_norm[te_idx],))
    t4 = record_metrics("4_LogMel_CRNN_BiGRU", oof4, cm_y[tr_idx], te4, cm_y[te_idx], sum(p.numel() for p in m4.parameters()))

    # Arch 5
    oof5 = np.zeros((len(tr_idx), 3), dtype=np.float32)
    for fold_i, (f_tr, f_va) in enumerate(cv_splits):
        se = StandardScaler().fit(cm_em[tr_idx[f_tr]])
        sd = StandardScaler().fit(cm_dsp[tr_idx[f_tr]])
        m = train_torch_classifier(
            lambda: DualBranchFusionMLP(3072, 46, 3),
            (se.transform(cm_em[tr_idx[f_tr]]).astype(np.float32), sd.transform(cm_dsp[tr_idx[f_tr]]).astype(np.float32), cm_y[tr_idx[f_tr]]),
            (se.transform(cm_em[tr_idx[f_va]]).astype(np.float32), sd.transform(cm_dsp[tr_idx[f_va]]).astype(np.float32), cm_y[tr_idx[f_va]]),
            epochs=35, lr=8e-4, weight_decay=3e-2, seed=SEED + fold_i,
        )
        oof5[f_va] = eval_torch_logits(m, (se.transform(cm_em[tr_idx[f_va]]).astype(np.float32), sd.transform(cm_dsp[tr_idx[f_va]]).astype(np.float32)))
    se5 = StandardScaler().fit(cm_em[tr_idx])
    sd5 = StandardScaler().fit(cm_dsp[tr_idx])
    m5 = train_torch_classifier(
        lambda: DualBranchFusionMLP(3072, 46, 3),
        (se5.transform(cm_em[tr_idx]).astype(np.float32), sd5.transform(cm_dsp[tr_idx]).astype(np.float32), cm_y[tr_idx]),
        None, epochs=30, lr=8e-4, weight_decay=3e-2, seed=SEED,
    )
    te5 = eval_torch_logits(m5, (se5.transform(cm_em[te_idx]).astype(np.float32), sd5.transform(cm_dsp[te_idx]).astype(np.float32)))
    t5 = record_metrics("5_Fusion_YAMNet_DSP_MLP", oof5, cm_y[tr_idx], te5, cm_y[te_idx], sum(p.numel() for p in m5.parameters()))

    best_name = max(
        arch_results.keys(),
        key=lambda k: (arch_results[k]["cv_5fold_cat_disjoint"]["macro_f1"] + arch_results[k]["cv_5fold_cat_disjoint"]["balanced_accuracy"]) / 2.0,
    )
    print(f"\n>>> SELECTED STAGE B WINNER: {best_name}")

    torch.save({
        "best_name": best_name, "classes": STAGE_B_CLASSES, "mel_mean": mel_mean, "mel_std": mel_std,
        "sc1_mean": sc1.mean_.astype(np.float32), "sc1_scale": sc1.scale_.astype(np.float32), "clf1_coef": clf1.coef_.astype(np.float32), "clf1_int": clf1.intercept_.astype(np.float32), "t1": t1,
        "sc2_mean": sc2.mean_.astype(np.float32), "sc2_scale": sc2.scale_.astype(np.float32), "clf2_coef": clf2.coef_.astype(np.float32), "clf2_int": clf2.intercept_.astype(np.float32), "t2": t2,
        "m3_state": m3.state_dict(), "t3": t3, "m4_state": m4.state_dict(), "t4": t4,
        "se5_mean": se5.mean_.astype(np.float32), "se5_scale": se5.scale_.astype(np.float32),
        "sd5_mean": sd5.mean_.astype(np.float32), "sd5_scale": sd5.scale_.astype(np.float32),
        "m5_state": m5.state_dict(), "t5": t5,
    }, os.path.join(ARTIFACT_DIR, "stage_b_all.pt"))

    # ---------------- HOUSEHOLD NOISE STRESS TEST ----------------
    print("\n================== HOUSEHOLD NOISE STRESS TEST ==================")
    noise_stress = []
    for snr_db in [15, 10, 5]:
        nem = stress[f"snr{snr_db}_em"]
        ndsp = stress[f"snr{snr_db}_dsp"]
        nmel = ((stress[f"snr{snr_db}_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
        pa_n = softmax(scaler_a.transform(np.hstack([nem, ndsp])) @ clf_a.coef_.T + clf_a.intercept_)
        cat_det_rate = float(np.mean(np.argmax(pa_n, axis=1) == 0))
        if best_name == "1_DSP_LogisticRegression":
            logits_n = sc1.transform(ndsp) @ clf1.coef_.T + clf1.intercept_
        elif best_name == "2_YAMNet_Embeddings_Linear":
            logits_n = sc2.transform(nem) @ clf2.coef_.T + clf2.intercept_
        elif best_name == "3_LogMel_2D_CNN":
            logits_n = eval_torch_logits(m3, (nmel,))
        elif best_name == "4_LogMel_CRNN_BiGRU":
            logits_n = eval_torch_logits(m4, (nmel,))
        else:
            logits_n = eval_torch_logits(m5, (se5.transform(nem).astype(np.float32), sd5.transform(ndsp).astype(np.float32)))
        preds_n = np.argmax(logits_n, axis=1)
        row_s = {
            "snr_db": snr_db,
            "stage_a_meow_recall": round(cat_det_rate, 4),
            "stage_b_winner_accuracy": round(float(accuracy_score(cm_y[te_idx], preds_n)), 4),
            "stage_b_winner_macro_f1": round(float(f1_score(cm_y[te_idx], preds_n, average="macro")), 4),
        }
        noise_stress.append(row_s)
        print(f"  SNR {snr_db:>2} dB -> StageA meow_recall={row_s['stage_a_meow_recall']:.4f} | StageB macroF1={row_s['stage_b_winner_macro_f1']:.4f}")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "dataset_summary": {
            "total_clean_recordings": int(len(df)),
            "stage_a_train_recordings": int(len(train_indices)),
            "stage_a_test_recordings": int(len(test_indices)),
            "catmeows_total_clips": int(len(cm_df)),
            "catmeows_unique_cats": int(cm_df["cat_id"].nunique()),
            "catmeows_train_cats": sorted(cm_df.loc[tr_idx, "cat_id"].unique().tolist()),
            "catmeows_unseen_test_cats": sorted(cm_df.loc[te_idx, "cat_id"].unique().tolist()),
        },
        "stage_a_results": {
            "classes": STAGE_A_CLASSES,
            "zero_shot_yamnet_4class": {"accuracy": round(float(zs_acc), 4), "macro_f1": round(float(zs_mf1), 4)},
            "calibrated_fusion_5class": {
                "accuracy": round(float(sa_acc), 4),
                "balanced_accuracy": round(float(sa_bacc), 4),
                "macro_f1": round(float(sa_mf1), 4),
                "ece": sa_ece,
                "confusion_matrix": sa_cm.tolist(),
                "per_class": sa_rep,
            },
            "wikimedia_small_probe_check": probe_summary,
        },
        "stage_b_architecture_comparison": arch_results,
        "selected_stage_b_architecture": best_name,
        "household_noise_stress_test": noise_stress,
    }

    with open(os.path.join(REPORT_DIR, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved ml/reports/benchmark_results.json!")


if __name__ == "__main__":
    main()
