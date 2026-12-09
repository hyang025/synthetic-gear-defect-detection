"""Two targeted analyses for the final report:
1) LISA shift-augmented healthy memory (augment healthy_a with +-0.25, +-0.5, +-1.0 deg shifts)
   and test clean detection + 0..3 deg misalignment robustness.
2) PC-by-PC distribution & SNR analysis (PC 1..30) comparing healthy noise floor vs defect shift
   across spherical cavities AND all 7 rectangular crown angles (0, 15, 30, 45, 60, 75, 90 deg),
   plus PCA dimension sweep (d = 3, 5, 8, 10, 15, 20, 30).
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
from unified_evaluation import add_wilson, val_zero_fp_cutoff_lisa

OUT_DIR = CAPSTONE / "final/results"


def to_sqrt_avg2(binned, total, cases, indices):
    share = binned / np.maximum(total[:, None], 1e-12)
    x = np.sqrt(np.maximum(share, 0.0)).astype(np.float32)
    return avg_neighbor_pairs(x, cases, indices)


def shift_lisa_imgs(imgs, deg):
    if deg == 0.0:
        return imgs
    mm = 50.0 * np.tan(np.radians(deg))
    px = mm / (150.0 / 128.0)
    return np.stack([nd_shift(im, (0.0, px), order=1, mode="constant", cval=0.0) for im in imgs], axis=0)


def run_shift_augmentation(data, imgs):
    print("=== 1. LISA Shift-Augmented Healthy Memory ===", flush=True)
    bin_idx, bin_count = angle_bins_128()
    ha_mask = data["case"] == "healthy_a"
    ha_imgs = imgs[ha_mask]
    ha_cases = data["case"][ha_mask]
    ha_indices = data["index"][ha_mask]

    aug_degs = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
    aug_x_list = []
    for d in aug_degs:
        sh = shift_lisa_imgs(ha_imgs, d)
        b, t = images_to_angular_vectors(sh, bin_idx, bin_count)
        aug_x_list.append(to_sqrt_avg2(b, t, ha_cases, ha_indices))
    x_mem_aug = np.concatenate(aug_x_list, axis=0)
    print(f"  Augmented healthy memory shape: {x_mem_aug.shape}", flush=True)

    pca_aug = PCA(n_components=5, svd_solver="full").fit(x_mem_aug)
    nn_aug = NearestNeighbors(n_neighbors=3).fit(pca_aug.transform(x_mem_aug))

    # Clean evaluation on full dataset
    b_all, t_all = images_to_angular_vectors(imgs, bin_idx, bin_count)
    x_all = to_sqrt_avg2(b_all, t_all, data["case"], data["index"])
    s_clean = nn_aug.kneighbors(pca_aug.transform(x_all))[0].mean(axis=1)

    val_f1 = decision_metrics(s_clean, data, "train", 0, 17, cutoff=None)
    cut_f1 = val_f1["cutoff"]
    cut_0fp = val_zero_fp_cutoff_lisa(s_clean, data)
    test_f1 = add_wilson(decision_metrics(s_clean, data, "test", 18, 34, cutoff=cut_f1))
    test_0fp = add_wilson(decision_metrics(s_clean, data, "test", 18, 34, cutoff=cut_0fp))
    print(f"  [Shift-Aug Clean] F1-cut:  TP={test_f1['TP']} FN={test_f1['FN']} FP={test_f1['FP']} TN={test_f1['TN']} (AUC={test_f1['decision_auc']})", flush=True)
    print(f"  [Shift-Aug Clean] 0FP-cut: TP={test_0fp['TP']} FN={test_0fp['FN']} FP={test_0fp['FP']} TN={test_0fp['TN']}", flush=True)
    print(f"    by_size (0FP): {test_0fp['by_size']}", flush=True)

    # Misalignment sweep on test subset
    test_mask = ((data["case"] == "healthy_b") & (data["segment"] >= 18) & (data["segment"] <= 34)) | (data["role"] == "test")
    test_rows = np.flatnonzero(test_mask)
    data_sub = {k: (v[test_rows] if v.ndim > 0 else v) for k, v in data.items()}
    imgs_sub = imgs[test_rows]

    sweep = []
    for deg in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        sh = shift_lisa_imgs(imgs_sub, deg)
        bs, ts = images_to_angular_vectors(sh, bin_idx, bin_count)
        xs = to_sqrt_avg2(bs, ts, data_sub["case"], data_sub["index"])
        sc = nn_aug.kneighbors(pca_aug.transform(xs))[0].mean(axis=1)
        m_f1 = add_wilson(decision_metrics(sc, data_sub, "test", 18, 34, cutoff=cut_f1))
        m_0fp = add_wilson(decision_metrics(sc, data_sub, "test", 18, 34, cutoff=cut_0fp))
        sweep.append({"shift_deg": deg, "f1_cut": m_f1, "val_0fp_cut": m_0fp})
        print(f"  [Shift-Aug {deg:4.2f} deg] 0FP-cut: TP={m_0fp['TP']:2d} FP={m_0fp['FP']:2d} AUC={m_0fp['decision_auc']:.3f} | "
              f"F1-cut: TP={m_f1['TP']:2d} FP={m_f1['FP']:2d}", flush=True)

    return {
        "aug_degs": list(aug_degs),
        "val_f1": val_f1,
        "test_f1": test_f1,
        "test_0fp": test_0fp,
        "shift_sweep": sweep,
    }


def run_pc_distribution_and_7angle_analysis(data):
    print("=== 2. PC-by-PC Distribution & 7-Angle Orientation Analysis ===", flush=True)
    x_base = to_sqrt_avg2(data["binned"], data["total"], data["case"], data["index"])
    ha = data["case"] == "healthy_a"
    hb = data["case"] == "healthy_b"

    n_pcs = 30
    pca = PCA(n_components=n_pcs, svd_solver="full").fit(x_base[ha])
    z_base = pca.transform(x_base)
    z_ha_by_idx = {int(idx): z_base[r] for r, idx in zip(np.flatnonzero(ha), data["index"][ha])}

    # Healthy-to-healthy noise floor on each PC k = 1..30:
    # diff_healthy[i, k] = z_healthy_b[i, k] - z_healthy_a[same_angle, k]
    hb_rows = np.flatnonzero(hb)
    hb_diffs = np.stack([z_base[r] - z_ha_by_idx[int(data["index"][r])] for r in hb_rows], axis=0)
    sigma_healthy = np.std(hb_diffs, axis=0)  # (30,) exact healthy noise floor per PC!
    p99_healthy = np.percentile(np.abs(hb_diffs), 99.0, axis=0)  # (30,)

    # Load rectangular defects (0, 45, 90 from lisa_rect_and_stain.npz + 15, 30, 60, 75 from lisa_rect_extra_angles.npz)
    r1 = np.load(OUT_DIR / "lisa_rect_and_stain.npz")
    r2 = np.load(OUT_DIR / "lisa_rect_extra_angles.npz")

    x_r1 = to_sqrt_avg2(r1["binned"], r1["total"], r1["case"], r1["index"])
    z_r1 = pca.transform(x_r1)
    x_r2 = to_sqrt_avg2(r2["binned"], r2["total"], r2["case"], r2["index"])
    z_r2 = pca.transform(x_r2)

    # Collect per-PC SNR = max_frame(|z_damaged - z_healthy_same_angle|) / sigma_healthy for:
    # (a) Spherical Ø0.20 mm test cavities (15)
    # (b) Spherical Ø0.10 mm test cavities (15)
    # (c) Each of the 7 rectangular crown angles (0, 15, 30, 45, 60, 75, 90 deg, medium size 0.35x0.10x0.08 mm)
    def collect_snr_for_defect(rows, z_arr, idx_arr):
        diffs = np.stack([np.abs(z_arr[r] - z_ha_by_idx[int(idx_arr[r])]) for r in rows], axis=0)
        peak_abs = diffs.max(axis=0)  # (30,)
        return peak_abs / np.maximum(sigma_healthy, 1e-12)

    # Spherical test cavities
    test_pos = (data["role"] == "test") & (data["label"] == 1)
    sph20_snrs, sph10_snrs = [], []
    test_keys = sorted(set(str(c) + ":" + str(d) for c, d in zip(data["case"][test_pos], data["defect_id"][test_pos])))
    for key in test_keys:
        c_name, d_id = key.split(":")
        rows = np.flatnonzero(test_pos & (data["case"] == c_name) & (data["defect_id"] == d_id))
        snr = collect_snr_for_defect(rows, z_base, data["index"])
        diam = float(data["diameter_mm"][rows[0]])
        if diam > 0.15:
            sph20_snrs.append(snr)
        else:
            sph10_snrs.append(snr)
    sph20_med = np.median(np.stack(sph20_snrs), axis=0)
    sph10_med = np.median(np.stack(sph10_snrs), axis=0)

    # 7-angle medium crown rectangular slots
    rect7 = {}
    for ang, src_name, arr_obj, z_arr in [
        (0,  "RM_C00", r1, z_r1),
        (15, "RM_C15", r2, z_r2),
        (30, "RM_C30", r2, z_r2),
        (45, "RM_C45", r1, z_r1),
        (60, "RM_C60", r2, z_r2),
        (75, "RM_C75", r2, z_r2),
        (90, "RM_C90", r1, z_r1),
    ]:
        m = (arr_obj["defect_id"] == src_name) & (arr_obj["label"] == 1)
        rows = np.flatnonzero(m)
        snr = collect_snr_for_defect(rows, z_arr, arr_obj["index"])
        # Also compute PCA-5 energy survival on raw vector
        x_src = x_r1 if arr_obj is r1 else x_r2
        x_ha_by_idx = {int(idx): x_base[r] for r, idx in zip(np.flatnonzero(ha), data["index"][ha])}
        best_e, best_surv = -1.0, 0.0
        for r in rows:
            xh = x_ha_by_idx[int(arr_obj["index"][r])]
            xd = x_src[r]
            diff = xd - xh
            e_tot = float(np.dot(diff, diff))
            if e_tot > best_e:
                best_e = e_tot
                z5_d = pca.components_[:5] @ diff
                best_surv = float(np.dot(z5_d, z5_d)) / max(e_tot, 1e-12)
        rect7[str(ang)] = {
            "defect_id": src_name,
            "angle_deg": ang,
            "snr_per_pc": [round(float(v), 2) for v in snr],
            "top3_pcs": [int(i + 1) for i in np.argsort(snr)[::-1][:3]],
            "top3_snrs": [round(float(snr[i]), 2) for i in np.argsort(snr)[::-1][:3]],
            "pca5_energy_survival_frac": round(best_surv, 4),
        }
        print(f"  Rect {ang:2d}deg ({src_name}): PCA5_surv={best_surv*100:5.1f}% | top3 PCs={rect7[str(ang)]['top3_pcs']} (SNRs={rect7[str(ang)]['top3_snrs']})", flush=True)

    print("  Spherical Ø0.20 median SNR (PC 1..15):", [round(float(v), 1) for v in sph20_med[:15]], flush=True)
    print("  Spherical Ø0.10 median SNR (PC 1..15):", [round(float(v), 1) for v in sph10_med[:15]], flush=True)

    # PCA dimension sweep: d = 3, 5, 8, 10, 15, 20, 30 on spherical test + all 7 rect crown angles!
    dim_sweep = []
    for d in (3, 5, 8, 10, 15, 20, 30):
        nn = NearestNeighbors(n_neighbors=3).fit(z_base[ha, :d])
        s_b = nn.kneighbors(z_base[:, :d])[0].mean(axis=1)
        val_m = decision_metrics(s_b, data, "train", 0, 17, cutoff=None)
        cut_0fp = val_zero_fp_cutoff_lisa(s_b, data)
        test_0fp = add_wilson(decision_metrics(s_b, data, "test", 18, 34, cutoff=cut_0fp))
        # Score 7 rect crown angles at this d and cut_0fp
        s_r1 = nn.kneighbors(z_r1[:, :d])[0].mean(axis=1)
        s_r2 = nn.kneighbors(z_r2[:, :d])[0].mean(axis=1)
        rect_scores = {}
        rect_caught = 0
        for ang, src_name, arr_obj, s_arr in [
            (0, "RM_C00", r1, s_r1), (15, "RM_C15", r2, s_r2), (30, "RM_C30", r2, s_r2),
            (45, "RM_C45", r1, s_r1), (60, "RM_C60", r2, s_r2), (75, "RM_C75", r2, s_r2),
            (90, "RM_C90", r1, s_r1),
        ]:
            m = (arr_obj["defect_id"] == src_name) & (arr_obj["label"] == 1)
            pk = float(s_arr[m].max())
            ratio = round(pk / cut_0fp, 3)
            rect_scores[str(ang)] = ratio
            if pk > cut_0fp:
                rect_caught += 1
        # Also score small rect crown cuts (RS_C00, RS_C45, RS_C90)
        small_scores = {}
        for ang, src_name in [(0, "RS_C00"), (45, "RS_C45"), (90, "RS_C90")]:
            m = (r1["defect_id"] == src_name) & (r1["label"] == 1)
            small_scores[str(ang)] = round(float(s_r1[m].max() / cut_0fp), 3)

        dim_sweep.append({
            "n_pcs": d,
            "explained_var_pct": round(float(pca.explained_variance_ratio_[:d].sum() * 100.0), 2),
            "sph_test_0fp": test_0fp,
            "rect7_caught": rect_caught,
            "rect7_score_over_cut": rect_scores,
            "rect_small_crown_score_over_cut": small_scores,
        })
        print(f"  [PCA d={d:2d}, var={pca.explained_variance_ratio_[:d].sum()*100:5.2f}%] "
              f"Sph Test(0FP): TP={test_0fp['TP']:2d} FN={test_0fp['FN']:2d} FP={test_0fp['FP']:2d} AUC={test_0fp['decision_auc']:.3f} | "
              f"Rect7 caught={rect_caught}/7 | SmallCrown(0/45/90)={small_scores['0']:.2f}/{small_scores['45']:.2f}/{small_scores['90']:.2f}", flush=True)

    return {
        "n_pcs": n_pcs,
        "explained_var_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
        "sigma_healthy_per_pc": [round(float(v), 6) for v in sigma_healthy],
        "sph20_median_snr_per_pc": [round(float(v), 2) for v in sph20_med],
        "sph10_median_snr_per_pc": [round(float(v), 2) for v in sph10_med],
        "rect7_by_angle": rect7,
        "pca_dim_sweep": dim_sweep,
    }


def main():
    t0 = time.perf_counter()
    vec = np.load(CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz")
    data = {k: vec[k] for k in vec.files}
    imgs = np.load(OUT_DIR / "sequence_128.npz")["images"]

    shift_aug = run_shift_augmentation(data, imgs)
    pc_analysis = run_pc_distribution_and_7angle_analysis(data)

    out = {
        "lisa_shift_augmentation": shift_aug,
        "pc_distribution_and_7angle": pc_analysis,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "lisa_shift_aug_and_pc_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved lisa_shift_aug_and_pc_analysis.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
