"""Generate clean, presentation- and report-ready figures for the ML capstone final.

Rules followed:
- Every subplot has its own axis labels with units and its own tick labels.
- Clean titles without parenthetical explanations or internal file/run metadata.
- Few words, high contrast, readable at slide viewing distance.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
RES = CAPSTONE / "final/results"
FIG = CAPSTONE / "final/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_LISA = "#12806A"
C_LPC = "#D95F02"
C_VIS = "#3B6EA5"
C_WARN = "#C0392B"


def make_fig1_three_way(uni, vis512, rect_stain):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]}, layout="constrained")

    methods = [
        ("Visual PatchCore", vis512["test_0fp_cut"], C_VIS),
        ("LISA-Screen PatchCore", uni["core_3way"]["lisa_patchcore"]["val_0fp_cut"], C_LPC),
        ("LISA PCA + KNN", uni["core_3way"]["lisa_pca_knn"]["val_0fp_cut"], C_LISA),
    ]
    cats = ["Ø0.20 mm\ncavities", "Ø0.10 mm\ncavities", "Healthy teeth\nflagged"]
    x = np.arange(len(cats))
    w = 0.25

    for i, (label, m, color) in enumerate(methods):
        d20 = m["by_size"]["0.20"]
        d10 = m["by_size"]["0.10"]
        vals = [d20["rate_pct"], d10["rate_pct"], m["fp_rate_pct"]]
        los = [vals[0] - d20["wilson_95"][0], vals[1] - d10["wilson_95"][0], vals[2] - m["fp_wilson_95"][0]]
        his = [d20["wilson_95"][1] - vals[0], d10["wilson_95"][1] - vals[1], m["fp_wilson_95"][1] - vals[2]]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, color=color, label=label, edgecolor="white", linewidth=0.7)
        ax1.errorbar(x + (i - 1) * w, vals, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, min(v + 3, 103), f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Rate (%)")
    ax1.set_xlabel("Evaluation group")
    ax1.set_title("Clean Test Detection and False-Alarm Rates")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel 2: Stained healthy teeth (no geometric dent) false-alarm count out of 17
    vis_st_fp = vis512["stained_healthy"]["FP_0fp_cut"]
    lisa_st_fp = rect_stain["stained_healthy"]["FP"]
    n_st = rect_stain["stained_healthy"]["total_stained_healthy"]
    st_rates = [100.0 * vis_st_fp / n_st, 100.0 * lisa_st_fp / n_st]
    st_labels = ["Visual PatchCore", "LISA PCA + KNN"]
    bars2 = ax2.bar(st_labels, st_rates, width=0.48, color=[C_VIS, C_LISA], edgecolor="white")
    for b, fp_cnt, rate in zip(bars2, [vis_st_fp, lisa_st_fp], st_rates):
        ax2.text(b.get_x() + b.get_width() / 2, rate + 2.5, f"{fp_cnt}/{n_st}\n({rate:.0f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Healthy teeth flagged (%)")
    ax2.set_xlabel("Method")
    ax2.set_title("Surface Staining Without Geometric Damage")
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(FIG / "fig1_three_way_comparison.png", dpi=200)
    plt.close(fig)


def make_fig2_robustness(uni, vis_res):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), layout="constrained")

    # 1. Photon shot noise
    shot = uni["shot_noise_sweep"]
    labels = [s["photons_per_frame"] for s in shot]
    xs = np.arange(len(labels))
    lisa_fp = [100.0 * s["lisa_0fp"]["FP"] / 17.0 for s in shot]
    lisa_tp = [100.0 * s["lisa_0fp"]["TP"] / 30.0 for s in shot]
    pc_tp = [100.0 * s["pc_0fp"]["TP"] / 30.0 for s in shot]
    pc_fp = [100.0 * s["pc_0fp"]["FP"] / 17.0 for s in shot]
    ax = axes[0]
    ax.plot(xs, lisa_tp, "-o", color=C_LISA, lw=2, label="LISA detection")
    ax.plot(xs, lisa_fp, "--s", color=C_LISA, lw=1.8, alpha=0.75, label="LISA false alarms")
    ax.plot(xs, pc_tp, "-^", color=C_LPC, lw=2, label="LISA-PatchCore detection")
    ax.plot(xs, pc_fp, "--v", color=C_LPC, lw=1.8, alpha=0.75, label="LISA-PatchCore false alarms")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Clean", "1M", "300k", "100k", "30k", "10k"])
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Photons per frame (count)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Photon Shot Noise")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # 2. Brightness drift
    gain = uni["brightness_drift_sweep"]
    gs = [g["gain"] for g in gain]
    lisa_g_fp = [100.0 * g["lisa_0fp"]["FP"] / 17.0 for g in gain]
    lpc_g_fp = [100.0 * g["pc_0fp"]["FP"] / 17.0 for g in gain]
    vis_g_fp = [100.0 * g["test_0fp"]["FP"] / 17.0 for g in vis_res["brightness_sweep"]]
    ax = axes[1]
    ax.plot(gs, lisa_g_fp, "-o", color=C_LISA, lw=2.2, label="LISA PCA + KNN")
    ax.plot(gs, lpc_g_fp, "-^", color=C_LPC, lw=2.0, label="LISA-Screen PatchCore")
    ax.plot(gs, vis_g_fp, "-s", color=C_VIS, lw=2.0, label="Visual PatchCore")
    ax.axvline(1.0, color="#666666", ls=":", lw=1.0)
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Illumination gain (multiplier)")
    ax.set_ylabel("Healthy teeth flagged (%)")
    ax.set_title("Illumination Brightness Drift")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # 3. Angular misalignment
    sh = uni["angular_shift_sweep"]
    degs = [s["shift_deg"] for s in sh]
    lisa_s_fp = [100.0 * s["lisa_0fp"]["FP"] / 17.0 for s in sh]
    lpc_s_fp = [100.0 * s["pc_0fp"]["FP"] / 17.0 for s in sh]
    lisa_s_auc = [100.0 * s["lisa_0fp"]["decision_auc"] for s in sh]
    ax = axes[2]
    ax.plot(degs, lisa_s_fp, "-o", color=C_LISA, lw=2.2, label="LISA false alarms")
    ax.plot(degs, lpc_s_fp, "-^", color=C_LPC, lw=2.0, label="LISA-PatchCore false alarms")
    ax.plot(degs, lisa_s_auc, ":d", color="#2C3E50", lw=1.8, label="LISA decision ROC-AUC")
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Angular misalignment (degrees)")
    ax.set_ylabel("Rate or ROC-AUC (%)")
    ax.set_title("Screen Angular Misalignment")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    fig.savefig(FIG / "fig2_robustness_sweeps.png", dpi=200)
    plt.close(fig)


def make_fig3_rect_orientation(rect_stain):
    recs = rect_stain["rectangular_defects"]
    sph = rect_stain["spherical_test_survival"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    angles = [0, 45, 90]
    series = [
        ("rect_small", "crown", "0.20×0.06 mm crown", "-o", "#1B9E77"),
        ("rect_small", "top_edge", "0.20×0.06 mm edge", "--s", "#66A61E"),
        ("rect_medium", "crown", "0.35×0.10 mm crown", "-^", "#0B4F6C"),
        ("rect_medium", "top_edge", "0.35×0.10 mm edge", "--d", "#7570B3"),
    ]
    for case, kind, label, style, color in series:
        ys = [next(r["score_over_cutoff"] for r in recs if r["case"] == case and r["kind"] == kind and r["angle_deg"] == a) for a in angles]
        ax1.plot(angles, ys, style, color=color, lw=2.0, markersize=7, label=label)
    ax1.axhline(1.0, color=C_WARN, ls="--", lw=1.3, label="Decision cutoff")
    ax1.set_xticks(angles)
    ax1.set_xlabel("Slot orientation relative to laser line (degrees)")
    ax1.set_ylabel("Anomaly score / cutoff (ratio)")
    ax1.set_title("LISA Score Across Rectangular Slot Orientations")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="best")

    # Right panel: PCA-5 scattering energy survival (%)
    groups = ["Spherical\nØ0.20 mm", "Spherical\nØ0.10 mm", "Rect 0°", "Rect 45°", "Rect 90°"]
    vals_list = [
        [100.0 * s["pca5_energy_survival_frac"] for s in sph if s["diameter_mm"] == 0.2],
        [100.0 * s["pca5_energy_survival_frac"] for s in sph if s["diameter_mm"] == 0.1],
        [100.0 * r["pca5_energy_survival_frac"] for r in recs if r["angle_deg"] == 0],
        [100.0 * r["pca5_energy_survival_frac"] for r in recs if r["angle_deg"] == 45],
        [100.0 * r["pca5_energy_survival_frac"] for r in recs if r["angle_deg"] == 90],
    ]
    means = [float(np.mean(v)) for v in vals_list]
    colors = ["#4C72B0", "#8172B2", C_LISA, C_LISA, C_LISA]
    bars = ax2.bar(groups, means, color=colors, width=0.55, alpha=0.85, edgecolor="white")
    for idx, v in enumerate(vals_list):
        jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0.0]
        ax2.scatter(np.full(len(v), idx) + jitter, v, color="#111111", s=22, zorder=4)
    for b, m in zip(bars, means):
        ax2.text(b.get_x() + b.get_width() / 2, m + 2.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, max(max(max(v) for v in vals_list) + 12, 55))
    ax2.set_xlabel("Defect geometry and orientation")
    ax2.set_ylabel("Difference energy retained by PCA-5 (%)")
    ax2.set_title("Defect Scattering Energy Retained by Healthy PCA-5")
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(FIG / "fig3_rect_orientation_pca.png", dpi=200)
    plt.close(fig)


def make_fig4_pca_explainability(rect_stain):
    em = np.load(RES / "explain_maps.npz")
    comps = em["pca5_components"]  # (5, 40, 40)
    evr = rect_stain["pca5_explained_variance_ratio"]

    # Figure 4a: 5 PCA basis maps
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.1), layout="constrained")
    extent = [-40, 40, -40, 40]
    for i, ax in enumerate(axes):
        vmax = float(np.abs(comps[i]).max())
        ax.imshow(comps[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
        ax.set_title(f"PC {i+1} · {evr[i]*100:.1f}% var")
        ax.set_xlabel("Horizontal angle (deg)")
        ax.set_ylabel("Vertical angle (deg)")
        ax.set_xticks([-30, 0, 30])
        ax.set_yticks([-30, 0, 30])
    fig.savefig(FIG / "fig4a_pca5_basis_maps.png", dpi=200)
    plt.close(fig)

    # Figure 4b: Raw diff -> PCA-5 retained -> PCA-5 discarded for Sphere vs Rect 0 deg vs Rect 90 deg
    cases = [
        ("d020_gear_1:G1_D4", "Spherical Ø0.20 mm crown"),
        ("RM_C00", "Rectangular 0° crown"),
        ("RM_C90", "Rectangular 90° crown"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.2), layout="constrained")
    col_titles = ["Raw angular difference", "Retained in PCA-5", "Discarded residual"]
    for row, (key, rlabel) in enumerate(cases):
        raw = em[f"diff_{key}"]
        in5 = em[f"in5_{key}"]
        out5 = em[f"out5_{key}"]
        vmax = float(max(np.abs(raw).max(), 1e-6))
        for col, (arr, ctitle) in enumerate(zip([raw, in5, out5], col_titles)):
            ax = axes[row, col]
            ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
            ax.set_title(f"{rlabel}\n{ctitle}" if row == 0 else ctitle, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{rlabel}\nVertical angle (deg)", fontsize=9.5)
            else:
                ax.set_ylabel("Vertical angle (deg)", fontsize=9.5)
            ax.set_xlabel("Horizontal angle (deg)", fontsize=9.5)
            ax.set_xticks([-30, 0, 30])
            ax.set_yticks([-30, 0, 30])
    fig.savefig(FIG / "fig4b_pca5_decomposition.png", dpi=200)
    plt.close(fig)


def make_fig5_visual_heatmaps():
    vis_imgs = np.load(RES / "visual_dataset_512/visual_512.npz")["images_01"]
    vis_rec = json.loads((RES / "visual_dataset_512/records.json").read_text())
    vis_npz = np.load(RES / "visual_patchcore_512_maps.npz")
    maps = vis_npz["maps"]
    scores = vis_npz["scores"]
    cut = float(vis_npz["cut_0fp"])

    # Pick 4 representative test teeth: healthy, Ø0.20 mm crown, Ø0.10 mm edge, stained healthy
    idx_healthy = next(r["idx"] for r in vis_rec if r["role"] == "healthy_test" and r["tooth"] == 20)
    idx_d20 = next(r["idx"] for r in vis_rec if r["role"] == "damaged_test" and r["diameter_mm"] == 0.2 and r["kind"] == "crown")
    idx_d10 = next(r["idx"] for r in vis_rec if r["role"] == "damaged_test" and r["diameter_mm"] == 0.1 and r["kind"] == "top_edge")
    idx_stain = next(r["idx"] for r in vis_rec if r["role"] == "stained_healthy_test" and r["tooth"] == 20)

    picks = [
        (idx_healthy, "Healthy tooth"),
        (idx_d20, "Ø0.20 mm cavity"),
        (idx_d10, "Ø0.10 mm cavity"),
        (idx_stain, "Stained healthy tooth"),
    ]
    vmax = float(max(maps[i].max() for i, _ in picks))
    vmin = float(min(maps[i].min() for i, _ in picks))

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4), layout="constrained")
    ext = [-3.3, 3.3, -3.3, 3.3]
    for col, (idx, title) in enumerate(picks):
        ax_top = axes[0, col]
        ax_top.imshow(vis_imgs[idx], extent=ext)
        ax_top.set_title(title)
        ax_top.set_xlabel("X position (mm)")
        ax_top.set_ylabel("Y position (mm)")
        ax_top.set_xticks([-3, 0, 3])
        ax_top.set_yticks([-3, 0, 3])

        ax_bot = axes[1, col]
        up_map = zoom(maps[idx], 512 / maps[idx].shape[0], order=1)
        ax_bot.imshow(vis_imgs[idx], extent=ext, alpha=0.55)
        ax_bot.imshow(up_map, cmap="inferno", vmin=vmin, vmax=vmax, alpha=0.55, extent=ext)
        ax_bot.set_title(f"Score / cutoff = {scores[idx]/cut:.2f}×")
        ax_bot.set_xlabel("X position (mm)")
        ax_bot.set_ylabel("Y position (mm)")
        ax_bot.set_xticks([-3, 0, 3])
        ax_bot.set_yticks([-3, 0, 3])

    fig.savefig(FIG / "fig5_visual_heatmaps.png", dpi=200)
    plt.close(fig)


def main():
    uni = json.loads((RES / "unified_evaluation.json").read_text())
    vis512 = json.loads((RES / "visual_patchcore_512_results.json").read_text())
    rect_stain = json.loads((RES / "rect_stain_explain_results.json").read_text())

    make_fig1_three_way(uni, vis512, rect_stain)
    make_fig2_robustness(uni, vis512)
    make_fig3_rect_orientation(rect_stain)
    make_fig4_pca_explainability(rect_stain)
    make_fig5_visual_heatmaps()
    print("All 6 final figures generated in", FIG, flush=True)


if __name__ == "__main__":
    main()
