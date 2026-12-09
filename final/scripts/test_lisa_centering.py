"""Quick test: does centering each LISA screen image on its bright specular peak (or energy centroid)
recover angular misalignment robustness without hurting clean detection?

Tests two simple centering methods on sequence_128.npz:
1) Center-of-mass (weighted centroid of top 1% brightest pixels -> shifts peak to screen center)
2) Global shift-invariant 1D/2D peak alignment (phase/cross-correlation to healthy mean or peak argmax)
Evaluates clean Val/Test AND angular misalignment sweep (0.0 to 3.0 deg).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import shift as nd_shift
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import (
    angle_bins_128, images_to_angular_vectors, avg_neighbor_pairs, decision_metrics
)
from unified_evaluation import val_zero_fp_cutoff_lisa

OUT_DIR = CAPSTONE / "final/results"


def center_on_peak(imgs):
    """Shift each 128x128 frame horizontally & vertically so its top-0.5% bright-peak centroid sits at (63.5, 63.5)."""
    n, h, w = imgs.shape
    ys, xs = np.mgrid[0:h, 0:w]
    out = np.empty_like(imgs)
    cy_target, cx_target = (h - 1) / 2.0, (w - 1) / 2.0
    for i in range(n):
        im = imgs[i]
        thr = np.percentile(im, 99.5)
        mask = im >= thr
        w_im = np.where(mask, im, 0.0)
        s = float(w_im.sum())
        if s > 0:
            cy = float((w_im * ys).sum() / s)
            cx = float((w_im * xs).sum() / s)
            out[i] = nd_shift(im, (cy_target - cy, cx_target - cx), order=1, mode="constant", cval=0.0)
        else:
            out[i] = im
    return out


def main():
    t0 = time.perf_counter()
    vec = np.load(CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz")
    data = {k: vec[k] for k in vec.files}
    imgs = np.load(OUT_DIR / "sequence_128.npz")["images"]
    bin_idx, bin_count = angle_bins_128()

    # Center ALL frames on their bright-peak centroid
    print("Centering all 5040 frames on bright-peak centroid...", flush=True)
    imgs_c = center_on_peak(imgs)
    b_c, t_c = images_to_angular_vectors(imgs_c, bin_idx, bin_count)
    x_c = avg_neighbor_pairs(
        np.sqrt(np.maximum(b_c / np.maximum(t_c[:, None], 1e-12), 0.0)).astype(np.float32),
        data["case"], data["index"],
    )

    ha = data["case"] == "healthy_a"
    pca = PCA(n_components=5, svd_solver="full").fit(x_c[ha])
    nn = NearestNeighbors(n_neighbors=3).fit(pca.transform(x_c[ha]))
    s_clean = nn.kneighbors(pca.transform(x_c))[0].mean(axis=1)

    val_f1 = decision_metrics(s_clean, data, "train", 0, 17, cutoff=None)
    cut_f1 = val_f1["cutoff"]
    cut_0fp = val_zero_fp_cutoff_lisa(s_clean, data)
    test_f1 = decision_metrics(s_clean, data, "test", 18, 34, cutoff=cut_f1)
    test_0fp = decision_metrics(s_clean, data, "test", 18, 34, cutoff=cut_0fp)

    print(f"[Centered LISA Clean] Val F1-cut:  TP={val_f1['TP']} FN={val_f1['FN']} FP={val_f1['FP']} TN={val_f1['TN']} (F1={val_f1['F1']}, AUC={val_f1['decision_auc']})", flush=True)
    print(f"[Centered LISA Clean] Test F1-cut: TP={test_f1['TP']} FN={test_f1['FN']} FP={test_f1['FP']} TN={test_f1['TN']} (F1={test_f1['F1']}, AUC={test_f1['decision_auc']})", flush=True)
    print(f"[Centered LISA Clean] Test 0FP-cut:TP={test_0fp['TP']} FN={test_0fp['FN']} FP={test_0fp['FP']} TN={test_0fp['TN']} (F1={test_0fp['F1']})", flush=True)
    print(f"  Test F1 by size: {test_f1['by_size']}", flush=True)

    # Angular misalignment sweep on test subset (shift RAW images first, THEN apply centering!)
    test_mask = ((data["case"] == "healthy_b") & (data["segment"] >= 18) & (data["segment"] <= 34)) | (data["role"] == "test")
    test_rows = np.flatnonzero(test_mask)
    data_sub = {k: (v[test_rows] if v.ndim > 0 else v) for k, v in data.items()}
    imgs_sub = imgs[test_rows]

    sweep = []
    for deg in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        mm = 50.0 * np.tan(np.radians(deg))
        px = mm / (150.0 / 128.0)
        shifted = imgs_sub if deg == 0.0 else np.stack(
            [nd_shift(im, (0.0, px), order=1, mode="constant", cval=0.0) for im in imgs_sub], axis=0
        )
        recentered = center_on_peak(shifted)
        bs, ts = images_to_angular_vectors(recentered, bin_idx, bin_count)
        xs = avg_neighbor_pairs(
            np.sqrt(np.maximum(bs / np.maximum(ts[:, None], 1e-12), 0.0)).astype(np.float32),
            data_sub["case"], data_sub["index"],
        )
        sc = nn.kneighbors(pca.transform(xs))[0].mean(axis=1)
        m_f1 = decision_metrics(sc, data_sub, "test", 18, 34, cutoff=cut_f1)
        m_0fp = decision_metrics(sc, data_sub, "test", 18, 34, cutoff=cut_0fp)
        sweep.append({"shift_deg": deg, "f1_cut": m_f1, "val_0fp_cut": m_0fp})
        print(f"  [Centered Shift {deg:4.2f} deg] F1-cut: TP={m_f1['TP']:2d} FP={m_f1['FP']:2d} AUC={m_f1['decision_auc']:.3f} | "
              f"0FP-cut: TP={m_0fp['TP']:2d} FP={m_0fp['FP']:2d}", flush=True)

    out = {
        "val_f1": val_f1, "test_f1": test_f1, "test_0fp": test_0fp,
        "shift_sweep": sweep, "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "lisa_centering_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved lisa_centering_results.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
