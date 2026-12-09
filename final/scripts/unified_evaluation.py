"""Unified, fair 3-way evaluation (Visual PatchCore vs LISA-screen PatchCore vs LISA PCA/KNN)
at both Validation F1-max and Validation 0-FP cutoffs + threshold-free Decision ROC-AUC + refined robustness sweeps.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import shift as nd_shift
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import (
    PatchCoreWRN50, angle_bins_128, images_to_angular_vectors,
    avg_neighbor_pairs, decision_metrics, prep_patchcore_images,
)
from eval_visual_patchcore import eval_split as vis_eval_split

OUT_DIR = CAPSTONE / "final/results"


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)]


def val_zero_fp_cutoff_lisa(scores, data):
    neg_mask = (data["case"] == "healthy_b") & (data["segment"] >= 0) & (data["segment"] <= 17)
    segs = data["segment"][neg_mask]
    sc = scores[neg_mask]
    tooth_max = [float(sc[segs == s].max()) for s in set(segs.tolist())]
    return float(max(tooth_max))


def val_zero_fp_cutoff_vis(scores, records):
    neg_idx = [r["idx"] for r in records if r["role"] == "healthy_val"]
    return float(max(scores[i] for i in neg_idx))


def add_wilson(m):
    tp, fn, fp, tn = m["TP"], m["FN"], m["FP"], m["TN"]
    m = dict(m)
    m["det_rate_pct"] = round(100.0 * tp / max(tp + fn, 1), 1)
    m["det_wilson_95"] = wilson(tp, tp + fn)
    m["fp_rate_pct"] = round(100.0 * fp / max(fp + tn, 1), 1)
    m["fp_wilson_95"] = wilson(fp, fp + tn)
    if "by_size" in m:
        for sz, d in m["by_size"].items():
            d["rate_pct"] = round(100.0 * d["caught"] / max(d["total"], 1), 1)
            d["wilson_95"] = wilson(d["caught"], d["total"])
    return m


def main():
    t0 = time.perf_counter()
    vec = np.load(CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz")
    data = {k: vec[k] for k in vec.files}
    imgs = np.load(OUT_DIR / "sequence_128.npz")["images"]
    clean_npz = np.load(OUT_DIR / "lisa_pc_clean_scores.npz")
    vis_npz = np.load(OUT_DIR / "visual_patchcore_maps.npz")
    vis_records = json.loads((OUT_DIR / "visual_dataset/records.json").read_text())

    # --- 1. Core 3-way comparison at BOTH F1-max cutoff AND 0-FP validation cutoff ---
    # (a) LISA PCA/KNN (512x512 exact milestone vectors)
    share512 = data["binned"] / np.maximum(data["total"][:, None], 1e-12)
    x512 = avg_neighbor_pairs(np.sqrt(np.maximum(share512, 0.0)).astype(np.float32), data["case"], data["index"])
    ha = data["case"] == "healthy_a"
    pca512 = PCA(n_components=5, svd_solver="full").fit(x512[ha])
    nn512 = NearestNeighbors(n_neighbors=3).fit(pca512.transform(x512[ha]))
    s_lisa512 = nn512.kneighbors(pca512.transform(x512))[0].mean(axis=1)
    lisa_f1_val = decision_metrics(s_lisa512, data, "train", 0, 17, cutoff=None)
    lisa_f1_test = add_wilson(decision_metrics(s_lisa512, data, "test", 18, 34, cutoff=lisa_f1_val["cutoff"]))
    lisa_0fp_cut = val_zero_fp_cutoff_lisa(s_lisa512, data)
    lisa_0fp_test = add_wilson(decision_metrics(s_lisa512, data, "test", 18, 34, cutoff=lisa_0fp_cut))

    # (b) LISA-screen PatchCore (exact same sequence_0p1875_25mm)
    s_lisa_pc = clean_npz["pc_scores"]
    lpc_f1_val = decision_metrics(s_lisa_pc, data, "train", 0, 17, cutoff=None)
    lpc_f1_test = add_wilson(decision_metrics(s_lisa_pc, data, "test", 18, 34, cutoff=lpc_f1_val["cutoff"]))
    lpc_0fp_cut = val_zero_fp_cutoff_lisa(s_lisa_pc, data)
    lpc_0fp_test = add_wilson(decision_metrics(s_lisa_pc, data, "test", 18, 34, cutoff=lpc_0fp_cut))

    # (c) Plain Visual PatchCore (direct-view camera on exact same 35-tooth gear meshes)
    s_vis = vis_npz["scores"]
    vis_f1_val = vis_eval_split(s_vis, vis_records, "damaged_val", "healthy_val", cutoff=None)
    vis_f1_test = add_wilson(vis_eval_split(s_vis, vis_records, "damaged_test", "healthy_test", cutoff=vis_f1_val["cutoff"]))
    vis_0fp_cut = val_zero_fp_cutoff_vis(s_vis, vis_records)
    vis_0fp_test = add_wilson(vis_eval_split(s_vis, vis_records, "damaged_test", "healthy_test", cutoff=vis_0fp_cut))

    # Visual PatchCore on stained healthy teeth at BOTH cutoffs
    stain_idx = [r["idx"] for r in vis_records if r["role"] == "stained_healthy_test"]
    stain_s = np.array([s_vis[i] for i in stain_idx])
    vis_stain_f1_fp = int((stain_s > vis_f1_val["cutoff"]).sum())
    vis_stain_0fp_fp = int((stain_s > vis_0fp_cut).sum())

    print("=== 3-WAY CLEAN TEST COMPARISON (30 cavities, 17 healthy teeth) ===", flush=True)
    for name, f1m, zfp in [
        ("Visual PatchCore", vis_f1_test, vis_0fp_test),
        ("LISA-screen PatchCore", lpc_f1_test, lpc_0fp_test),
        ("LISA PCA/KNN", lisa_f1_test, lisa_0fp_test),
    ]:
        print(f"  {name:22s} | AUC={f1m['decision_auc']:.3f} | "
              f"F1-cut: TP={f1m['TP']:2d} FN={f1m['FN']:2d} FP={f1m['FP']:2d} TN={f1m['TN']:2d} (F1={f1m['F1']:.3f}) | "
              f"0FP-val cut: TP={zfp['TP']:2d} FN={zfp['FN']:2d} FP={zfp['FP']:2d} TN={zfp['TN']:2d} (F1={zfp['F1']:.3f})", flush=True)
    print(f"  Visual PatchCore stained healthy: FP={vis_stain_f1_fp}/17 (F1-cut), FP={vis_stain_0fp_fp}/17 (0FP-val cut)", flush=True)

    # --- 2. Refined Realistic Robustness Sweeps (LISA PCA/KNN vs LISA-screen PatchCore) ---
    # Fit LISA 128 and LISA-screen PatchCore (sqrt_fixed_avg0, same as best) on healthy_a
    bin_idx, bin_count = angle_bins_128()
    b128, t128 = images_to_angular_vectors(imgs, bin_idx, bin_count)
    x128 = avg_neighbor_pairs(np.sqrt(np.maximum(b128 / np.maximum(t128[:, None], 1e-12), 0.0)).astype(np.float32),
                              data["case"], data["index"])
    pca128 = PCA(n_components=5, svd_solver="full").fit(x128[ha])
    nn128 = NearestNeighbors(n_neighbors=3).fit(pca128.transform(x128[ha]))
    s128_clean = nn128.kneighbors(pca128.transform(x128))[0].mean(axis=1)
    cut128_f1 = decision_metrics(s128_clean, data, "train", 0, 17, cutoff=None)["cutoff"]
    cut128_0fp = val_zero_fp_cutoff_lisa(s128_clean, data)

    pc = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.01, num_neighbors=9, seed=42)
    train_y, ref_scale = prep_patchcore_images(imgs[ha], "sqrt_fixed", ref_scale=None, avg2=False)
    pc.fit(train_y)

    # Restrict perturbation scoring to test rows ONLY (1407 frames instead of 5040 -> 3.5x faster!)
    test_mask = ((data["case"] == "healthy_b") & (data["segment"] >= 18) & (data["segment"] <= 34)) | (data["role"] == "test")
    test_rows = np.flatnonzero(test_mask)
    data_sub = {k: (v[test_rows] if v.ndim > 0 else v) for k, v in data.items()}
    imgs_sub = imgs[test_rows]

    def eval_corrupted_subset(corr_sub):
        b_c, t_c = images_to_angular_vectors(corr_sub, bin_idx, bin_count)
        x_c = avg_neighbor_pairs(np.sqrt(np.maximum(b_c / np.maximum(t_c[:, None], 1e-12), 0.0)).astype(np.float32),
                                 data_sub["case"], data_sub["index"])
        sl = nn128.kneighbors(pca128.transform(x_c))[0].mean(axis=1)
        lisa_f1 = decision_metrics(sl, data_sub, "test", 18, 34, cutoff=cut128_f1)
        lisa_0fp = decision_metrics(sl, data_sub, "test", 18, 34, cutoff=cut128_0fp)

        y_c, _ = prep_patchcore_images(corr_sub, "sqrt_fixed", ref_scale=ref_scale, avg2=False)
        sp = pc.score(y_c)
        pc_f1 = decision_metrics(sp, data_sub, "test", 18, 34, cutoff=lpc_f1_val["cutoff"])
        pc_0fp = decision_metrics(sp, data_sub, "test", 18, 34, cutoff=lpc_0fp_cut)
        return {"lisa_f1": lisa_f1, "lisa_0fp": lisa_0fp, "pc_f1": pc_f1, "pc_0fp": pc_0fp}

    rng = np.random.default_rng(2026)

    # 2a. Realistic Photon Shot Noise (Poisson photon count per frame)
    shot_sweep = []
    frame_sums = imgs_sub.reshape(len(imgs_sub), -1).sum(axis=1, keepdims=True)
    mean_frame_sum = float(frame_sums.mean())
    for n_photons in (None, 1e6, 3e5, 1e5, 3e4, 1e4):
        if n_photons is None:
            corr = imgs_sub
            label = "clean"
        else:
            lam = np.maximum(imgs_sub / mean_frame_sum * n_photons, 0.0)
            corr = rng.poisson(lam).astype(np.float32) * (mean_frame_sum / n_photons)
            label = f"{int(n_photons)}"
        res = eval_corrupted_subset(corr)
        shot_sweep.append({"photons_per_frame": label, **res})
        print(f"[Shot noise {label:>7s}] LISA(0FP): TP={res['lisa_0fp']['TP']:2d} FP={res['lisa_0fp']['FP']:2d} AUC={res['lisa_0fp']['decision_auc']:.3f} | "
              f"PC(0FP): TP={res['pc_0fp']['TP']:2d} FP={res['pc_0fp']['FP']:2d} AUC={res['pc_0fp']['decision_auc']:.3f}", flush=True)

    # 2b. Fine Angular Misalignment / Screen Shift (smooth sub-pixel shift)
    shift_sweep = []
    for deg in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        mm = 50.0 * np.tan(np.radians(deg))
        px = mm / (150.0 / 128.0)
        if deg == 0.0:
            corr = imgs_sub
        else:
            corr = np.stack([nd_shift(im, (0.0, px), order=1, mode="constant", cval=0.0) for im in imgs_sub], axis=0)
        res = eval_corrupted_subset(corr)
        shift_sweep.append({"shift_deg": deg, "shift_px": round(float(px), 3), **res})
        print(f"[Shift {deg:4.2f} deg] LISA(0FP): TP={res['lisa_0fp']['TP']:2d} FP={res['lisa_0fp']['FP']:2d} AUC={res['lisa_0fp']['decision_auc']:.3f} | "
              f"PC(0FP): TP={res['pc_0fp']['TP']:2d} FP={res['pc_0fp']['FP']:2d} AUC={res['pc_0fp']['decision_auc']:.3f}", flush=True)

    # 2c. Brightness / Laser Power Drift
    gain_sweep = []
    for gain in (0.5, 0.75, 1.0, 1.25, 1.5):
        corr = imgs_sub * gain
        res = eval_corrupted_subset(corr)
        gain_sweep.append({"gain": gain, **res})
        print(f"[Gain  {gain:4.2f}x]    LISA(0FP): TP={res['lisa_0fp']['TP']:2d} FP={res['lisa_0fp']['FP']:2d} AUC={res['lisa_0fp']['decision_auc']:.3f} | "
              f"PC(0FP): TP={res['pc_0fp']['TP']:2d} FP={res['pc_0fp']['FP']:2d} AUC={res['pc_0fp']['decision_auc']:.3f}", flush=True)

    summary = {
        "core_3way": {
            "visual_patchcore": {"f1_cut": vis_f1_test, "val_0fp_cut": vis_0fp_test,
                                 "stained_fp_f1": vis_stain_f1_fp, "stained_fp_0fp": vis_stain_0fp_fp},
            "lisa_patchcore": {"f1_cut": lpc_f1_test, "val_0fp_cut": lpc_0fp_test},
            "lisa_pca_knn": {"f1_cut": lisa_f1_test, "val_0fp_cut": lisa_0fp_test},
        },
        "shot_noise_sweep": shot_sweep,
        "angular_shift_sweep": shift_sweep,
        "brightness_drift_sweep": gain_sweep,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "unified_evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved unified_evaluation.json in {summary['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
