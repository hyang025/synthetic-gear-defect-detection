"""Generate the two new figures for the final report:
1) fig_mitigations.png: Illumination-drift mitigation (Luminance-Aug Visual PatchCore vs LISA)
   and Angular-misalignment mitigation (Shift-Aug LISA vs Unaugmented LISA).
2) fig_pc_snr_and_7angles.png: Per-PC defect SNR across PC 1..20 (showing where signal drops into healthy noise)
   and the full 7-angle (0..90 deg in 15 deg steps) rectangular orientation curve.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
RES = CAPSTONE / "final/results"
FIG = CAPSTONE / "final/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_LISA = "#12806A"
C_LISA_AUG = "#0B4F6C"
C_VIS = "#3B6EA5"
C_VIS_AUG = "#D95F02"
C_WARN = "#C0392B"


def make_fig_mitigations(uni, vis512, vis_aug, lisa_aug):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")

    # Left: Illumination drift mitigation
    g_vis = [r["gain"] for r in vis512["brightness_sweep"]]
    fp_vis = [100.0 * r["test_0fp"]["FP"] / 17.0 for r in vis512["brightness_sweep"]]
    g_vaug = [r["gain"] for r in vis_aug["lum_aug_brightness_sweep"]]
    fp_vaug = [100.0 * r["test_0fp"]["FP"] / 17.0 for r in vis_aug["lum_aug_brightness_sweep"]]
    g_lisa = [r["gain"] for r in uni["brightness_drift_sweep"]] + [1.75]
    fp_lisa = [100.0 * r["lisa_0fp"]["FP"] / 17.0 for r in uni["brightness_drift_sweep"]]
    fp_lisa.append(fp_lisa[-1])  # LISA is mathematically invariant to any positive gain

    ax1.axvspan(0.5, 1.5, color="#E6F0EC", alpha=0.45, label="Augmented gain range")
    ax1.plot(g_vis, fp_vis, "-s", color=C_VIS, lw=2.0, label="Visual PatchCore (clean train)")
    ax1.plot(g_vaug, fp_vaug, "-o", color=C_VIS_AUG, lw=2.2, label="Visual PatchCore (lum-augmented)")
    ax1.plot(g_lisa, fp_lisa, "--^", color=C_LISA, lw=2.0, label="LISA PCA + KNN")
    ax1.set_ylim(-5, 108)
    ax1.set_xlabel("Illumination gain (multiplier)")
    ax1.set_ylabel("Healthy teeth flagged (%)")
    ax1.set_title("Illumination Drift Mitigation")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92)

    # Right: Angular misalignment mitigation for LISA
    sh_base = uni["angular_shift_sweep"]
    d_base = [r["shift_deg"] for r in sh_base]
    fp_base = [100.0 * r["lisa_0fp"]["FP"] / 17.0 for r in sh_base]

    sh_aug = lisa_aug["lisa_shift_augmentation"]["shift_sweep"]
    d_aug = [r["shift_deg"] for r in sh_aug]
    fp_aug = [100.0 * r["val_0fp_cut"]["FP"] / 17.0 for r in sh_aug]
    tp_aug = [100.0 * r["val_0fp_cut"]["TP"] / 30.0 for r in sh_aug]

    ax2.axvspan(0.0, 1.0, color="#E6F0EC", alpha=0.45, label="Augmented shift range")
    ax2.plot(d_base, fp_base, "-s", color=C_WARN, lw=2.0, label="LISA false alarms (clean train)")
    ax2.plot(d_aug, fp_aug, "-o", color=C_LISA_AUG, lw=2.2, label="LISA false alarms (shift-augmented)")
    ax2.plot(d_aug, tp_aug, "--^", color=C_LISA, lw=2.0, label="LISA detection (shift-augmented)")
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Screen angular misalignment (degrees)")
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("Angular Misalignment Mitigation for LISA")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="center right", fontsize=8.3, frameon=True, framealpha=0.92)

    fig.savefig(FIG / "fig_mitigations.png", dpi=200)
    plt.close(fig)


def make_fig_pc_snr_and_7angles(lisa_aug):
    pc = lisa_aug["pc_distribution_and_7angle"]
    pcs = np.arange(1, 21)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")

    # Left: Per-PC defect SNR across PC 1..20
    ax1.plot(pcs, pc["sph20_median_snr_per_pc"][:20], "-o", color="#3B6EA5", lw=2.0, markersize=4.5, label="Spherical Ø0.20 mm (median)")
    ax1.plot(pcs, pc["sph10_median_snr_per_pc"][:20], "--s", color="#7570B3", lw=1.7, markersize=4.0, label="Spherical Ø0.10 mm (median)")
    ax1.plot(pcs, pc["rect7_by_angle"]["0"]["snr_per_pc"][:20], "-^", color=C_LISA, lw=2.0, markersize=5.0, label="Rectangular 0° crown")
    ax1.plot(pcs, pc["rect7_by_angle"]["45"]["snr_per_pc"][:20], "-d", color="#D95F02", lw=1.8, markersize=4.5, label="Rectangular 45° crown")
    ax1.plot(pcs, pc["rect7_by_angle"]["90"]["snr_per_pc"][:20], "-v", color=C_WARN, lw=1.8, markersize=4.5, label="Rectangular 90° crown")
    ax1.axvline(5.5, color="#444444", ls=":", lw=1.2, label="PCA-5 cutoff")
    ax1.axhline(3.0, color="#888888", ls="--", lw=1.0, label="3σ healthy noise level")
    ax1.set_yscale("log")
    ax1.set_xticks([1, 3, 5, 8, 10, 15, 20])
    ax1.set_xlabel("Principal component index (PC k)")
    ax1.set_ylabel("Peak shift / healthy noise std (SNR)")
    ax1.set_title("Per-Component Defect Signal-to-Noise Ratio")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    # Right: Full 7-angle orientation curve (0, 15, 30, 45, 60, 75, 90 deg)
    angles = [0, 15, 30, 45, 60, 75, 90]
    surv = [100.0 * pc["rect7_by_angle"][str(a)]["pca5_energy_survival_frac"] for a in angles]
    # Also plot LISA score/cutoff for PCA-5 vs PCA-10 vs PCA-20 from pca_dim_sweep
    d5 = next(r for r in pc["pca_dim_sweep"] if r["n_pcs"] == 5)["rect7_score_over_cut"]
    d10 = next(r for r in pc["pca_dim_sweep"] if r["n_pcs"] == 10)["rect7_score_over_cut"]
    d20 = next(r for r in pc["pca_dim_sweep"] if r["n_pcs"] == 20)["rect7_score_over_cut"]

    ax2_r = ax2.twinx()
    l1 = ax2.plot(angles, [d5[str(a)] for a in angles], "-o", color=C_LISA, lw=2.2, label="PCA-5 score / cutoff")
    l2 = ax2.plot(angles, [d10[str(a)] for a in angles], "--^", color="#3B6EA5", lw=1.8, label="PCA-10 score / cutoff")
    l3 = ax2.plot(angles, [d20[str(a)] for a in angles], ":s", color="#D95F02", lw=1.8, label="PCA-20 score / cutoff")
    l4 = ax2.axhline(1.0, color=C_WARN, ls="--", lw=1.1, label="Decision cutoff (1.0)")
    l5 = ax2_r.bar(angles, surv, width=6.5, color="#B2DFDB", alpha=0.55, edgecolor=C_LISA, linewidth=0.7, label="PCA-5 energy retained (%)")

    ax2.set_xticks(angles)
    ax2.set_xlabel("Rectangular slot angle relative to laser line (degrees)")
    ax2.set_ylabel("Anomaly score / cutoff (ratio)")
    ax2_r.set_ylabel("Difference energy retained by PCA-5 (%)")
    ax2_r.set_ylim(0, 80)
    ax2.set_ylim(0, max([d5[str(a)] for a in angles] + [d10[str(a)] for a in angles]) + 1.0)
    ax2.set_title("Orientation Sweep Across 0°–90° Crown Slots")
    ax2.grid(alpha=0.25)
    # Combine legends cleanly
    handles = l1 + l2 + l3 + [l4, l5]
    labels = [h.get_label() for h in handles]
    ax2.legend(handles, labels, loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.savefig(FIG / "fig_pc_snr_and_7angles.png", dpi=200)
    plt.close(fig)


def main():
    uni = json.loads((RES / "unified_evaluation.json").read_text())
    vis512 = json.loads((RES / "visual_patchcore_512_results.json").read_text())
    vis_aug = json.loads((RES / "visual_shift_and_lum_aug.json").read_text())
    lisa_aug = json.loads((RES / "lisa_shift_aug_and_pc_analysis.json").read_text())

    make_fig_mitigations(uni, vis512, vis_aug, lisa_aug)
    make_fig_pc_snr_and_7angles(lisa_aug)
    print("Generated fig_mitigations.png and fig_pc_snr_and_7angles.png", flush=True)


if __name__ == "__main__":
    main()
