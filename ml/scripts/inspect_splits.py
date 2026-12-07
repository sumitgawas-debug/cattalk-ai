import os
import numpy as np
import pandas as pd

CACHE = r"C:\Users\sumit\.gemini\antigravity\brain\fab6e175-00dd-4033-9f64-57de9f8be95a\scratch\cache"
df = pd.read_csv(os.path.join(CACHE, "metadata.csv"))
npz = np.load(os.path.join(CACHE, "features.npz"))
em_mean = npz["em_mean"]

print("=== DUPLICATES BY SHA16 ===")
dups = df[df.duplicated(subset=["sha16"], keep=False)]
print(dups[["filename", "source", "stage_a_label", "sha16"]])

print("\n=== NEAR-DUPLICATES BY EMBEDDING COSINE > 0.992 (among cat/purr/hiss/growl/yowl) ===")
cat_mask = df["stage_a_label"].isin(["meow", "purr", "hiss", "growl", "yowl"]).values
cat_idx = np.where(cat_mask)[0]
norms = em_mean[cat_idx] / (np.linalg.norm(em_mean[cat_idx], axis=1, keepdims=True) + 1e-8)
sim = norms @ norms.T
np.fill_diagonal(sim, 0.0)
pairs = np.argwhere(sim > 0.992)
seen_pairs = set()
for a, b in pairs:
    ia, ib = int(cat_idx[a]), int(cat_idx[b])
    if ia < ib and (ia, ib) not in seen_pairs:
        seen_pairs.add((ia, ib))
        print(f"  cos={sim[a,b]:.4f} | {df.loc[ia,'source']}:{df.loc[ia,'filename']} <-> {df.loc[ib,'source']}:{df.loc[ib,'filename']}")

print("\n=== YAMNET ZERO-SHOT ON PURR / HISS / GROWL / YOWL / MEOW / SPEECH / NOISE ===")
for lbl in ["meow", "purr", "yowl", "growl", "hiss", "human_speech", "background_noise"]:
    sub = df[df["stage_a_label"] == lbl]
    print(f"\n[{lbl}] n={len(sub)}")
    cols = ["yamnet_cat", "yamnet_meow", "yamnet_purr", "yamnet_hiss", "yamnet_growl", "yamnet_yowl", "yamnet_speech"]
    print(sub[cols].mean().round(3).to_dict())
    if len(sub) <= 20:
        for _, r in sub.iterrows():
            print(f"   {r['filename'][:38]:<38} cat={r['yamnet_cat']:.2f} meow={r['yamnet_meow']:.2f} purr={r['yamnet_purr']:.2f} hiss={r['yamnet_hiss']:.2f} growl={r['yamnet_growl']:.2f} yowl={r['yamnet_yowl']:.2f}")

print("\n=== CATMEOWS PER-CAT BREAKDOWN ===")
cm = df[df["source"] == "catmeows"]
ct = pd.crosstab(cm["cat_id"], cm["stage_b_label"])
ct["breed"] = cm.groupby("cat_id")["breed"].first()
ct["sex"] = cm.groupby("cat_id")["sex"].first()
ct["total"] = ct[["brushing", "isolation", "waiting_for_food"]].sum(axis=1)
print(ct.sort_values("total", ascending=False))
