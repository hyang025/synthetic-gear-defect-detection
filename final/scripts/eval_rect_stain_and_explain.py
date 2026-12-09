"""Evaluate LISA PCA/KNN on:
1) 17 stained healthy teeth (no geometry change)
2) 12 rectangular/oriented defects (0, 45, 90 deg; small & medium; crown & top_edge)
3) PCA-5 explainability: 5 basis maps + in-subspace vs out-of-subspace energy survival by geometry/orientation.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
VEC_PATH = CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz"
NEW_PATH = CAPSTONE / "final/results/lisa_rect_and_stain.npz"
OUT_DIR = CAPSTONE / "final/results"


def to_sqrt_avg2(binned, total, cases, indices):
    share = binned / np.maximum(total[:, None], 1e-12)
    x = np.sqrt(np.maximum(share, 0.0)).astype(np.float32)
    out = x.copy()
    for i in range(len(cases) - 1):
        if cases[i] == cases[i + 1] and indices[i + 1] == indices[i] + 1:
            out[i] = 0.5 * (x[i] + x[i + 1])
    return out


def main():
    base = np.load(VEC_PATH)
    x_base = to_sqrt_avg2(base["binned"], base["total"], base["case"], base["index"])
    ha_mask = base["case"] == "healthy_a"
    x_ha = x_base[ha_mask]
    ha_idx = base["index"][ha_mask]
    # Map frame index -> healthy_a averaged vector for exact same-angle difference maps
    ha_by_idx = {int(idx): x_ha[i] for i, idx in enumerate(ha_idx)}

    # Fit exact milestone PCA(5) + KNN(3) and also PCA(20) + KNN(3) for comparison
    pca5 = PCA(n_components=5, svd_solver="full").fit(x_ha)
    nn5 = NearestNeighbors(n_neighbors=3).fit(pca5.transform(x_ha))
    pca20 = PCA(n_components=20, svd_solver="full").fit(x_ha)
    nn20 = NearestNeighbors(n_neighbors=3).fit(pca20.transform(x_ha))

    # Load frozen milestone cutoff (0.000947458...)
    cut_info = json.loads((CAPSTONE / "mitsuba/outputs/knn_pca_25mm/test_cutoff.json").read_text())
    cutoff = float(cut_info["cutoff"])

    # Also compute PCA-5 residual cutoff on validation (healthy_b seg 0..17 vs train cavities)
    z_base = pca5.transform(x_base)
    resid_base = np.linalg.norm(x_base - pca5.inverse_transform(z_base), axis=1)

    new = np.load(NEW_PATH)
    x_new = to_sqrt_avg2(new["binned"], new["total"], new["case"], new["index"])
    z_new5 = pca5.transform(x_new)
    s_new5 = nn5.kneighbors(z_new5)[0].mean(axis=1)
    z_new20 = pca20.transform(x_new)
    s_new20 = nn20.kneighbors(z_new20)[0].mean(axis=1)
    resid_new = np.linalg.norm(x_new - pca5.inverse_transform(z_new5), axis=1)

    # 1. Stained healthy teeth (teeth 18-34, NO dent)
    st_mask = new["group"] == "stained_healthy"
    stain_teeth = sorted(set(int(t) for t in new["tooth"][st_mask]))
    stain_res = {}
    stain_fp = 0
    for t in stain_teeth:
        m = st_mask & (new["tooth"] == t)
        peak = float(s_new5[m].max())
        flagged = peak > cutoff
        if flagged:
            stain_fp += 1
        stain_res[str(t)] = {"max_score": peak, "score_over_cutoff": round(peak / cutoff, 3), "flagged": flagged}
    ratios = [v["score_over_cutoff"] for v in stain_res.values()]
    stain_summary = {
        "cutoff": cutoff,
        "FP": stain_fp,
        "TN": len(stain_teeth) - stain_fp,
        "total_stained_healthy": len(stain_teeth),
        "flagged_teeth": [int(t) for t, v in stain_res.items() if v["flagged"]],
        "score_over_cutoff_min": min(ratios),
        "score_over_cutoff_median": round(float(np.median(ratios)), 3),
        "score_over_cutoff_max": max(ratios),
        "per_tooth": stain_res,
    }
    print(f"[LISA Stained Healthy] FP={stain_fp}/{len(stain_teeth)}, TN={len(stain_teeth)-stain_fp}/{len(stain_teeth)} "
          f"(score/cut median={stain_summary['score_over_cutoff_median']}x, max={stain_summary['score_over_cutoff_max']}x)", flush=True)

    # 2. Rectangular / oriented defects
    rect_mask = (new["group"] == "rect") & (new["label"] == 1)
    rect_ids = sorted(set(str(d) for d in new["defect_id"][rect_mask]))
    rect_records = []
    explain_diff = {}
    explain_in5 = {}
    explain_out5 = {}

    for did in rect_ids:
        m = rect_mask & (new["defect_id"] == did)
        rows = np.flatnonzero(m)
        best_r = rows[int(np.argmax(s_new5[rows]))]
        peak5 = float(s_new5[best_r])
        peak20 = float(s_new20[best_r])
        caught = peak5 > cutoff
        frame_idx = int(new["index"][best_r])
        # Decompose diff = x_damaged - x_healthy_same_angle into PCA-5 subspace vs residual
        xh = ha_by_idx[frame_idx]
        xd = x_new[best_r]
        diff = xd - xh
        diff_in = pca5.inverse_transform(pca5.transform(xd[None]))[0] - pca5.inverse_transform(pca5.transform(xh[None]))[0]
        diff_out = diff - diff_in
        e_tot = float(np.dot(diff, diff))
        e_in = float(np.dot(diff_in, diff_in))
        frac_in = e_in / max(e_tot, 1e-12)

        rec = {
            "defect_id": did,
            "case": str(new["case"][best_r]),
            "kind": str(new["kind"][best_r]),
            "angle_deg": float(new["rect_angle_deg"][best_r]),
            "length_mm": float(new["length_mm"][best_r]),
            "width_mm": float(new["width_mm"][best_r]),
            "depth_mm": float(new["depth_mm"][best_r]),
            "score_pca5": peak5,
            "score_over_cutoff": round(peak5 / cutoff, 3),
            "caught": caught,
            "score_pca20": peak20,
            "resid_pca5": float(resid_new[best_r]),
            "diff_energy_total": e_tot,
            "pca5_energy_survival_frac": round(frac_in, 4),
        }
        rect_records.append(rec)
        explain_diff[did] = diff.reshape(40, 40)
        explain_in5[did] = diff_in.reshape(40, 40)
        explain_out5[did] = diff_out.reshape(40, 40)
        print(f"  [{did}] {rec['case']} {rec['kind']} {rec['angle_deg']:4.0f}deg: "
              f"score/cut={rec['score_over_cutoff']:5.2f}x caught={str(caught):5s} | PCA5_survival={frac_in*100:5.1f}%", flush=True)

    # Also compute PCA-5 energy survival for spherical test cavities (d020 & d010) for comparison!
    sph_survival = []
    test_pos = (base["role"] == "test") & (base["label"] == 1)
    z_base_all = pca5.transform(x_base)
    s_base_all = nn5.kneighbors(z_base_all)[0].mean(axis=1)
    test_keys = sorted(set(str(c) + ":" + str(d) for c, d in zip(base["case"][test_pos], base["defect_id"][test_pos])))
    for key in test_keys:
        c_name, d_id = key.split(":")
        m = test_pos & (base["case"] == c_name) & (base["defect_id"] == d_id)
        rows = np.flatnonzero(m)
        best_r = rows[int(np.argmax(s_base_all[rows]))]
        xh = ha_by_idx[int(base["index"][best_r])]
        xd = x_base[best_r]
        diff = xd - xh
        diff_in = pca5.inverse_transform(pca5.transform(xd[None]))[0] - pca5.inverse_transform(pca5.transform(xh[None]))[0]
        frac_in = float(np.dot(diff_in, diff_in)) / max(float(np.dot(diff, diff)), 1e-12)
        sph_survival.append({
            "key": key, "kind": str(base["kind"][best_r]), "diameter_mm": float(base["diameter_mm"][best_r]),
            "score_over_cutoff": round(float(s_base_all[best_r] / cutoff), 3),
            "caught": bool(s_base_all[best_r] > cutoff),
            "pca5_energy_survival_frac": round(frac_in, 4),
        })
        if key in ("d020_gear_1:G1_D4", "d010_gear_1:G1_D4", "d010_gear_1:G1_D2"):
            explain_diff[key] = diff.reshape(40, 40)
            explain_in5[key] = diff_in.reshape(40, 40)
            explain_out5[key] = (diff - diff_in).reshape(40, 40)

    rect_caught = sum(r["caught"] for r in rect_records)
    print(f"[LISA Rectangular Total] Caught {rect_caught}/{len(rect_records)}", flush=True)
    for ang in (0.0, 45.0, 90.0):
        sub = [r for r in rect_records if r["angle_deg"] == ang]
        c_n = sum(r["caught"] for r in sub)
        med_surv = float(np.median([r["pca5_energy_survival_frac"] for r in sub]))
        med_sc = float(np.median([r["score_over_cutoff"] for r in sub]))
        print(f"  Orientation {ang:2.0f}deg: caught {c_n}/{len(sub)}, median score/cut={med_sc:.2f}x, median PCA5 survival={med_surv*100:.1f}%", flush=True)

    out = {
        "pca5_explained_variance_ratio": [round(float(v), 5) for v in pca5.explained_variance_ratio_],
        "pca5_explained_variance_total": round(float(pca5.explained_variance_ratio_.sum()), 5),
        "stained_healthy": stain_summary,
        "rectangular_defects": rect_records,
        "spherical_test_survival": sph_survival,
    }
    (OUT_DIR / "rect_stain_explain_results.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(
        OUT_DIR / "explain_maps.npz",
        pca5_components=pca5.components_.reshape(5, 40, 40),
        pca5_mean=pca5.mean_.reshape(40, 40),
        **{f"diff_{k}": v for k, v in explain_diff.items()},
        **{f"in5_{k}": v for k, v in explain_in5.items()},
        **{f"out5_{k}": v for k, v in explain_out5.items()},
    )
    print("Saved rect_stain_explain_results.json and explain_maps.npz", flush=True)


if __name__ == "__main__":
    main()
