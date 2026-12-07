"""
Automated ML artifact, ONNX schema, numerical invariant, and DSP parity tests.
"""
import hashlib
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "public", "models")
REPORTS_DIR = os.path.join(REPO_ROOT, "ml", "reports")
sys.path.insert(0, os.path.join(REPO_ROOT, "ml", "scripts"))
from shared_dsp import compute_canonical_dsp


def test_model_manifest_and_checksums():
    manifest_path = os.path.join(MODELS_DIR, "model_manifest.json")
    assert os.path.exists(manifest_path), "Missing model_manifest.json"
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    assert len(manifest["models"]) == 3

    for entry in manifest["models"]:
        rel = entry["artifactPath"].lstrip("/")
        fpath = os.path.join(REPO_ROOT, "public", rel)
        assert os.path.exists(fpath), f"Missing ONNX artifact {fpath}"
        assert os.path.getsize(fpath) == entry["sizeBytes"]
        h = hashlib.sha256(open(fpath, "rb").read()).hexdigest()
        assert h == entry["checksumSha256"], f"Checksum mismatch for {rel}"
        onnx.checker.check_model(fpath)


def test_onnx_inference_shapes_and_calibration():
    ym = ort.InferenceSession(os.path.join(MODELS_DIR, "yamnet_core.onnx"), providers=["CPUExecutionProvider"])
    patches = np.random.default_rng(7).normal(0, 1, size=(2, 96, 64)).astype(np.float32)
    outs = ym.run(None, {"mel_patches": patches})
    names = [o.name for o in ym.get_outputs()]
    out_map = dict(zip(names, outs))
    assert out_map["scores"].shape == (2, 521)
    assert out_map["embeddings"].shape == (2, 1024)
    assert np.all(np.isfinite(out_map["scores"]))

    sa = ort.InferenceSession(os.path.join(MODELS_DIR, "cattalk_stage_a.onnx"), providers=["CPUExecutionProvider"])
    x_a = np.zeros((1, 3118), dtype=np.float32)
    p_a = sa.run(None, {"features": x_a})[0]
    assert p_a.shape == (1, 5)
    assert abs(float(np.sum(p_a)) - 1.0) < 1e-4

    sb = ort.InferenceSession(os.path.join(MODELS_DIR, "cattalk_stage_b_context.onnx"), providers=["CPUExecutionProvider"])
    feeds = {}
    for inp in sb.get_inputs():
        if inp.name == "yamnet_embeddings":
            feeds[inp.name] = np.zeros((1, 3072), dtype=np.float32)
        elif inp.name == "dsp_features":
            feeds[inp.name] = np.zeros((1, 46), dtype=np.float32)
        elif inp.name == "log_mel":
            feeds[inp.name] = np.zeros((1, 192, 64), dtype=np.float32)
    p_b = sb.run(None, feeds)[0]
    assert p_b.shape == (1, 3)
    assert abs(float(np.sum(p_b)) - 1.0) < 1e-4


def test_canonical_dsp_outputs_46_finite_features_and_purr_modulation():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Simulated 27 Hz amplitude-modulated purr tone vs pure 440 Hz tone
    purr_wave = (0.15 * (0.5 + 0.5 * np.sin(2 * np.pi * 27.0 * t)) * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    vec = compute_canonical_dsp(purr_wave, sr)
    assert vec.shape == (46,)
    assert np.all(np.isfinite(vec))
    # Index 21 is purr_ratio (20-55 Hz modulation)
    assert vec[21] > 0.35


def test_benchmark_report_has_no_cat_leakage_and_meets_stage_a_gates():
    rep_path = os.path.join(REPORTS_DIR, "benchmark_results.json")
    assert os.path.exists(rep_path)
    rep = json.load(open(rep_path, encoding="utf-8"))
    tr_cats = set(rep["dataset_summary"]["catmeows_train_cats"])
    te_cats = set(rep["dataset_summary"]["catmeows_unseen_test_cats"])
    assert tr_cats.isdisjoint(te_cats), "Cat leakage detected!"
    assert rep["stage_a_results"]["calibrated_fusion_5class"]["macro_f1"] >= 0.90
