"""
CatTalk AI — ONNX Export & Numerical Parity Verification Pipeline.
Exports:
  1. public/models/yamnet_core.onnx + yamnet_mel_matrix.json + yamnet_class_map.json
  2. public/models/cattalk_stage_a.onnx
  3. public/models/cattalk_stage_b_context.onnx (winning Stage B architecture from benchmark)
  4. public/models/model_manifest.json (with SHA-256 checksums, sizes, and verified metrics)
"""
import csv
import hashlib
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf_keras
import tf2onnx
import torch
import torch.nn as nn

BASE = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\downloads"
ARTIFACT_DIR = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\trained_models"
REPO_ROOT = r"c:\Users\sumit\OneDrive\Desktop\elli speaking"
MODELS_OUT = os.path.join(REPO_ROOT, "public", "models")
REPORTS_DIR = os.path.join(REPO_ROOT, "ml", "reports")
os.makedirs(MODELS_OUT, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "yamnet_src"))
import params as yamnet_params
import yamnet as yamnet_model
import features as features_lib


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Export YAMNet Core ([batch, 96, 64] -> [scores (521), embeddings (1024)])
# ---------------------------------------------------------------------------
print("Building and exporting yamnet_core.onnx...")
ym_p = yamnet_params.Params()
full_ym = yamnet_model.yamnet_frames_model(ym_p)
full_ym.load_weights(os.path.join(BASE, "yamnet.h5"))

mel_input = tf_keras.Input(shape=(ym_p.patch_frames, ym_p.patch_bands), dtype=tf.float32, name="mel_patches")
core_preds, core_emb = yamnet_model.yamnet(mel_input, ym_p)
core_model = tf_keras.Model(inputs=mel_input, outputs={"scores": core_preds, "embeddings": core_emb}, name="yamnet_core")
core_model.set_weights(full_ym.get_weights())

yamnet_onnx_path = os.path.join(MODELS_OUT, "yamnet_core.onnx")
spec = (tf.TensorSpec((None, 96, 64), tf.float32, name="mel_patches"),)
tf2onnx.convert.from_keras(core_model, input_signature=spec, opset=15, output_path=yamnet_onnx_path)

# Ensure deterministic output tensor names ('scores', 'embeddings') in ONNX graph
ym_proto = onnx.load(yamnet_onnx_path)
rename_map = {}
for out_vi in ym_proto.graph.output:
    dims = [d.dim_value for d in out_vi.type.tensor_type.shape.dim]
    if 521 in dims:
        rename_map[out_vi.name] = "scores"
        out_vi.name = "scores"
    elif 1024 in dims:
        rename_map[out_vi.name] = "embeddings"
        out_vi.name = "embeddings"
for node in ym_proto.graph.node:
    for idx, iname in enumerate(node.input):
        if iname in rename_map:
            node.input[idx] = rename_map[iname]
    for idx, oname in enumerate(node.output):
        if oname in rename_map:
            node.output[idx] = rename_map[oname]
onnx.save(ym_proto, yamnet_onnx_path)

# Verify numerical parity between TF yamnet.h5 and yamnet_core.onnx
rng = np.random.default_rng(42)
test_wave = (rng.normal(0, 0.1, size=16000 * 2)).astype(np.float32)
tf_scores, tf_emb, tf_logmel = full_ym(test_wave)
padded = features_lib.pad_waveform(tf.constant(test_wave), ym_p)
_, patches = features_lib.waveform_to_log_mel_spectrogram_patches(padded, ym_p)

ort_ym = ort.InferenceSession(yamnet_onnx_path, providers=["CPUExecutionProvider"])
ort_outs = ort_ym.run(None, {"mel_patches": patches.numpy().astype(np.float32)})
# tf2onnx output order check
out_names = [o.name for o in ort_ym.get_outputs()]
out_map = dict(zip(out_names, ort_outs))
max_sc_diff = float(np.max(np.abs(tf_scores.numpy() - out_map["scores"])))
max_em_diff = float(np.max(np.abs(tf_emb.numpy() - out_map["embeddings"])))
print(f"YAMNet ONNX parity verified! max_score_diff={max_sc_diff:.2e}, max_emb_diff={max_em_diff:.2e}, size={os.path.getsize(yamnet_onnx_path)/1e6:.2f} MB")
assert max_sc_diff < 1e-4 and max_em_diff < 1e-4

# Export exact TF linear_to_mel_weight_matrix [257, 64] & class map
mel_mat = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=ym_p.mel_bands,
    num_spectrogram_bins=257,
    sample_rate=ym_p.sample_rate,
    lower_edge_hertz=ym_p.mel_min_hz,
    upper_edge_hertz=ym_p.mel_max_hz,
).numpy().astype(np.float32)
with open(os.path.join(MODELS_OUT, "yamnet_mel_matrix.json"), "w", encoding="utf-8") as f:
    json.dump(np.round(mel_mat.reshape(-1), 6).tolist(), f)

with open(os.path.join(BASE, "yamnet_src", "yamnet_class_map.csv"), encoding="utf-8") as cf:
    rows = list(csv.DictReader(cf))
    class_list = [r["display_name"] for r in rows]
with open(os.path.join(MODELS_OUT, "yamnet_class_map.json"), "w", encoding="utf-8") as f:
    json.dump(class_list, f)


# ---------------------------------------------------------------------------
# 2. Export Stage A Gatekeeper ONNX ([batch, 3118] -> calibrated probabilities [batch, 5])
# ---------------------------------------------------------------------------
print("\nExporting cattalk_stage_a.onnx...")
sa = np.load(os.path.join(ARTIFACT_DIR, "stage_a_weights.npz"))

class StageAGraph(nn.Module):
    def __init__(self, mean, scale, coef, intercept):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.linear = nn.Linear(coef.shape[1], coef.shape[0])
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor(coef, dtype=torch.float32))
            self.linear.bias.copy_(torch.tensor(intercept, dtype=torch.float32))

    def forward(self, x):
        xn = (x - self.mean) / self.scale
        logits = self.linear(xn)
        return torch.softmax(logits, dim=-1)

stage_a_mod = StageAGraph(sa["mean"], sa["scale"], sa["coef"], sa["intercept"]).eval()
stage_a_onnx_path = os.path.join(MODELS_OUT, "cattalk_stage_a.onnx")
dummy_a = torch.randn(1, sa["coef"].shape[1], dtype=torch.float32)
torch.onnx.export(
    stage_a_mod,
    dummy_a,
    stage_a_onnx_path,
    input_names=["features"],
    output_names=["probabilities"],
    dynamic_axes={"features": {0: "batch"}, "probabilities": {0: "batch"}},
    opset_version=15,
    dynamo=False,
)
ort_a = ort.InferenceSession(stage_a_onnx_path, providers=["CPUExecutionProvider"])
with torch.no_grad():
    pt_a = stage_a_mod(dummy_a).numpy()
ox_a = ort_a.run(None, {"features": dummy_a.numpy()})[0]
diff_a = float(np.max(np.abs(pt_a - ox_a)))
print(f"Stage A ONNX parity verified! max_diff={diff_a:.2e}, size={os.path.getsize(stage_a_onnx_path)/1e3:.1f} KB")
assert diff_a < 1e-5


# ---------------------------------------------------------------------------
# 3. Export Winning Stage B Context Classifier ONNX
# ---------------------------------------------------------------------------
print("\nExporting winning Stage B Context ONNX...")
ckpt = torch.load(os.path.join(ARTIFACT_DIR, "stage_b_all.pt"), map_location="cpu", weights_only=False)
best_name = ckpt["best_name"]
print("Selected Stage B winner:", best_name)

stage_b_onnx_path = os.path.join(MODELS_OUT, "cattalk_stage_b_context.onnx")

if best_name in ("1_DSP_LogisticRegression", "2_YAMNet_Embeddings_Linear"):
    is_dsp = best_name.startswith("1_")
    mean = ckpt["sc1_mean"] if is_dsp else ckpt["sc2_mean"]
    scale = ckpt["sc1_scale"] if is_dsp else ckpt["sc2_scale"]
    coef = ckpt["clf1_coef"] if is_dsp else ckpt["clf2_coef"]
    inter = ckpt["clf1_int"] if is_dsp else ckpt["clf2_int"]
    temp = float(ckpt["t1"] if is_dsp else ckpt["t2"])

    class LinearContextGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
            self.register_buffer("temp", torch.tensor(temp, dtype=torch.float32))
            self.linear = nn.Linear(coef.shape[1], coef.shape[0])
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor(coef, dtype=torch.float32))
                self.linear.bias.copy_(torch.tensor(inter, dtype=torch.float32))

        def forward(self, x):
            xn = (x - self.mean) / self.scale
            return torch.softmax(self.linear(xn) / self.temp, dim=-1)

    mod_b = LinearContextGraph().eval()
    dummy_b = torch.randn(1, coef.shape[1], dtype=torch.float32)
    input_name = "dsp_features" if is_dsp else "yamnet_embeddings"
    torch.onnx.export(
        mod_b, dummy_b, stage_b_onnx_path,
        input_names=[input_name], output_names=["probabilities"],
        dynamic_axes={input_name: {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=15, dynamo=False,
    )
    ort_b = ort.InferenceSession(stage_b_onnx_path, providers=["CPUExecutionProvider"])
    pt_b = mod_b(dummy_b).detach().numpy()
    ox_b = ort_b.run(None, {input_name: dummy_b.numpy()})[0]
    stage_b_input_schema = [input_name]

elif best_name == "5_Fusion_YAMNet_DSP_MLP":
    from train_and_benchmark import DualBranchFusionMLP
    temp = float(ckpt["t5"])
    inner = DualBranchFusionMLP(3072, 46, 3)
    inner.load_state_dict(ckpt["m5_state"])
    inner.eval()

    class FusionGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("se_mean", torch.tensor(ckpt["se5_mean"], dtype=torch.float32))
            self.register_buffer("se_scale", torch.tensor(ckpt["se5_scale"], dtype=torch.float32))
            self.register_buffer("sd_mean", torch.tensor(ckpt["sd5_mean"], dtype=torch.float32))
            self.register_buffer("sd_scale", torch.tensor(ckpt["sd5_scale"], dtype=torch.float32))
            self.register_buffer("temp", torch.tensor(temp, dtype=torch.float32))
            self.inner = inner

        def forward(self, x_emb, x_dsp):
            en = (x_emb - self.se_mean) / self.se_scale
            dn = (x_dsp - self.sd_mean) / self.sd_scale
            return torch.softmax(self.inner(en, dn) / self.temp, dim=-1)

    mod_b = FusionGraph().eval()
    d_e = torch.randn(1, 3072, dtype=torch.float32)
    d_d = torch.randn(1, 46, dtype=torch.float32)
    torch.onnx.export(
        mod_b, (d_e, d_d), stage_b_onnx_path,
        input_names=["yamnet_embeddings", "dsp_features"], output_names=["probabilities"],
        dynamic_axes={"yamnet_embeddings": {0: "batch"}, "dsp_features": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=15, dynamo=False,
    )
    ort_b = ort.InferenceSession(stage_b_onnx_path, providers=["CPUExecutionProvider"])
    pt_b = mod_b(d_e, d_d).detach().numpy()
    ox_b = ort_b.run(None, {"yamnet_embeddings": d_e.numpy(), "dsp_features": d_d.numpy()})[0]
    stage_b_input_schema = ["yamnet_embeddings", "dsp_features"]

else:
    from train_and_benchmark import LogMelCNN, LogMelCRNN
    is_cnn = best_name.startswith("3_")
    temp = float(ckpt["t3"] if is_cnn else ckpt["t4"])
    inner = LogMelCNN(3) if is_cnn else LogMelCRNN(3)
    inner.load_state_dict(ckpt["m3_state" if is_cnn else "m4_state"])
    inner.eval()

    class MelGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mel_mean", torch.tensor(ckpt["mel_mean"], dtype=torch.float32))
            self.register_buffer("mel_std", torch.tensor(ckpt["mel_std"], dtype=torch.float32))
            self.register_buffer("temp", torch.tensor(temp, dtype=torch.float32))
            self.inner = inner

        def forward(self, log_mel):
            mn = (log_mel - self.mel_mean) / self.mel_std
            return torch.softmax(self.inner(mn) / self.temp, dim=-1)

    mod_b = MelGraph().eval()
    d_m = torch.randn(1, 192, 64, dtype=torch.float32)
    torch.onnx.export(
        mod_b, d_m, stage_b_onnx_path,
        input_names=["log_mel"], output_names=["probabilities"],
        dynamic_axes={"log_mel": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=15, dynamo=False,
    )
    ort_b = ort.InferenceSession(stage_b_onnx_path, providers=["CPUExecutionProvider"])
    pt_b = mod_b(d_m).detach().numpy()
    ox_b = ort_b.run(None, {"log_mel": d_m.numpy()})[0]
    stage_b_input_schema = ["log_mel"]

diff_b = float(np.max(np.abs(pt_b - ox_b)))
print(f"Stage B ONNX parity verified! max_diff={diff_b:.2e}, size={os.path.getsize(stage_b_onnx_path)/1e3:.1f} KB")
assert diff_b < 1e-4

# Load benchmark metrics for model manifest
bench = json.load(open(os.path.join(REPORTS_DIR, "benchmark_results.json"), encoding="utf-8"))
manifest = {
    "manifestVersion": "1.0.0",
    "generatedAt": bench["generated_at"],
    "models": [
        {
            "modelId": "yamnet-core-v1",
            "version": "1.0.0",
            "role": "Stage A Pretrained Acoustic Event Backbone & 1024-dim Embedding Extractor",
            "trainingDataset": "Google AudioSet-521",
            "license": "Apache-2.0 (Ontology CC-BY-SA-4.0)",
            "supportedCategories": ["521 AudioSet event classes (gated to feline/speech/noise/silence)"],
            "unsupportedCategories": ["Cat Chatter (AudioSet Chatter = crowd)", "Cat Chirp (AudioSet Chirp = bird)"],
            "validationMetrics": {"audioset_eval_mAP": 0.306, "onnx_parity_max_diff": round(max(max_sc_diff, max_em_diff), 7)},
            "artifactPath": "/models/yamnet_core.onnx",
            "checksumSha256": sha256_file(yamnet_onnx_path),
            "sizeBytes": os.path.getsize(yamnet_onnx_path),
        },
        {
            "modelId": "cattalk-stage-a-v1",
            "version": "1.0.0",
            "role": "Stage A Calibrated Vocalization & Noise/Speech Gatekeeper",
            "trainingDataset": "CatMeows + ESC-50 + Speech Commands v0.02 + Wikimedia + CatSound V2",
            "license": "MIT (Code) / Research evaluation on CC-BY-NC & CC-BY corpora",
            "supportedCategories": ["meow", "purr", "human_speech", "background_noise", "silence"],
            "unsupportedCategories": ["mew", "trill", "chirp", "chatter", "hiss (probe only)", "growl (probe only)", "yowl (probe only)"],
            "validationMetrics": {
                "held_out_accuracy": bench["stage_a_results"]["calibrated_fusion_5class"]["accuracy"],
                "held_out_balanced_accuracy": bench["stage_a_results"]["calibrated_fusion_5class"]["balanced_accuracy"],
                "held_out_macro_f1": bench["stage_a_results"]["calibrated_fusion_5class"]["macro_f1"],
                "ece": bench["stage_a_results"]["calibrated_fusion_5class"]["ece"],
            },
            "artifactPath": "/models/cattalk_stage_a.onnx",
            "checksumSha256": sha256_file(stage_a_onnx_path),
            "sizeBytes": os.path.getsize(stage_a_onnx_path),
        },
        {
            "modelId": "cattalk-stage-b-context-v1",
            "version": "1.0.0",
            "role": f"Stage B Feline Context Classifier ({best_name})",
            "selectedArchitecture": best_name,
            "inputNames": stage_b_input_schema,
            "trainingDataset": "CatMeows v1.0.2 (21 cats, strict cat-disjoint evaluation)",
            "license": "MIT (Code) / Evaluated on CatMeows CC-BY-NC-4.0",
            "supportedCategories": ["brushing", "isolation", "waiting_for_food"],
            "unsupportedCategories": ["All other household behaviors until owner-confirmed in personal learning"],
            "validationMetrics": {
                "cv_5fold_macro_f1": bench["stage_b_architecture_comparison"][best_name]["cv_5fold_cat_disjoint"]["macro_f1"],
                "unseen_cats_accuracy": bench["stage_b_architecture_comparison"][best_name]["held_out_unseen_cats"]["accuracy"],
                "unseen_cats_balanced_accuracy": bench["stage_b_architecture_comparison"][best_name]["held_out_unseen_cats"]["balanced_accuracy"],
                "unseen_cats_macro_f1": bench["stage_b_architecture_comparison"][best_name]["held_out_unseen_cats"]["macro_f1"],
                "ece": bench["stage_b_architecture_comparison"][best_name]["held_out_unseen_cats"]["ece"],
            },
            "artifactPath": "/models/cattalk_stage_b_context.onnx",
            "checksumSha256": sha256_file(stage_b_onnx_path),
            "sizeBytes": os.path.getsize(stage_b_onnx_path),
        },
    ],
    "benchmarkSummary": bench,
}

with open(os.path.join(MODELS_OUT, "model_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("\nSaved public/models/model_manifest.json successfully!")
