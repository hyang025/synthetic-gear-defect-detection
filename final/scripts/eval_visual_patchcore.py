"""Evaluate Plain Visual PatchCore on the direct-view capstone 35-tooth gear dataset + staining & corruptions.

Uses the exact same WRN50-2 PatchCore implementation and decision-level F1 cutoff rule as LISA-screen PatchCore.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import PatchCoreWRN50

VIS_DIR = CAPSTONE / "final/results/visual_dataset"
OUT_DIR = CAPSTONE / "final/results"


def eval_split(scores, records, pos_role, neg_role, cutoff=None):
    pos_idx = [r["idx"] for r in records if r["role"] == pos_role]
    neg_idx = [r["idx"] for r in records if r["role"] == neg_role]
    p_vals = np.array([scores[i] for i in pos_idx], dtype=np.float64)
    n_vals = np.array([scores[i] for i in neg_idx], dtype=np.float64)
    auc = float(roc_auc_score(np.r_[np.ones(len(p_vals)), np.zeros(len(n_vals))], np.r_[p_vals, n_vals])) if len(p_vals) > 0 and len(n_vals) > 0 else float("nan")

    if cutoff is None:
        all_vals = np.sort(np.unique(np.r_[p_vals, n_vals]))
        cands = np.r_[all_vals[0] - 1e-9, 0.5 * (all_vals[:-1] + all_vals[1:]), all_vals[-1] + 1e-9]
        best_f1, best_c = -1.0, float(cands[0])
        for c in cands:
            tp = int((p_vals > c).sum())
            fn = len(p_vals) - tp
            fp = int((n_vals > c).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_c = f1, float(c)
        cutoff = best_c

    tp = int((p_vals > cutoff).sum())
    fn = len(p_vals) - tp
    fp = int((n_vals > cutoff).sum())
    tn = len(n_vals) - fp
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    missed = []
    by_size = {}
    by_kind = {}
    for i in pos_idx:
        r = records[i]
        caught = bool(scores[i] > cutoff)
        d_key = f"{r['diameter_mm']:.2f}"
        by_size.setdefault(d_key, {"caught": 0, "total": 0})
        by_size[d_key]["total"] += 1
        by_kind.setdefault(r["kind"], {"caught": 0, "total": 0})
        by_kind[r["kind"]]["total"] += 1
        if caught:
            by_size[d_key]["caught"] += 1
            by_kind[r["kind"]]["caught"] += 1
        else:
            missed.append(f"{r['case']}:{r['defect_id']}")

    flagged = [records[i]["tooth"] for i in neg_idx if scores[i] > cutoff]
    return {
        "cutoff": float(cutoff),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "F1": round(f1, 4),
        "decision_auc": round(auc, 4) if not np.isnan(auc) else None,
        "missed": sorted(missed),
        "flagged_teeth": sorted(flagged),
        "by_size": by_size,
        "by_kind": by_kind,
    }


def main():
    t0 = time.perf_counter()
    imgs = np.load(VIS_DIR / "visual_256.npz")["images_01"]  # (227, 256, 256, 3)
    records = json.loads((VIS_DIR / "records.json").read_text())

    train_idx = [r["idx"] for r in records if r["role"] == "healthy_train"]
    pc = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.05, num_neighbors=9, seed=42)
    bank_shape = pc.fit(imgs[train_idx])
    print(f"Visual PatchCore bank: {list(bank_shape)}", flush=True)

    scores, maps = pc.score(imgs, batch_size=32, return_maps=True)

    val_m = eval_split(scores, records, "damaged_val", "healthy_val", cutoff=None)
    cut = val_m["cutoff"]
    test_m = eval_split(scores, records, "damaged_test", "healthy_test", cutoff=cut)

    # Staining test: 17 stained healthy teeth (NO geometric dent!) evaluated with frozen cutoff
    stain_idx = [r["idx"] for r in records if r["role"] == "stained_healthy_test"]
    stain_scores = np.array([scores[i] for i in stain_idx])
    stain_fp = int((stain_scores > cut).sum())
    stain_tn = len(stain_idx) - stain_fp
    stain_m = {
        "cutoff": float(cut),
        "FP": stain_fp,
        "TN": stain_tn,
        "total_stained_healthy": len(stain_idx),
        "flagged_teeth": sorted([records[i]["tooth"] for i in stain_idx if scores[i] > cut]),
        "score_over_cutoff_min": round(float(stain_scores.min() / cut), 3),
        "score_over_cutoff_median": round(float(np.median(stain_scores) / cut), 3),
        "score_over_cutoff_max": round(float(stain_scores.max() / cut), 3),
    }

    print(f"[Visual PatchCore] Val:  TP={val_m['TP']} FN={val_m['FN']} FP={val_m['FP']} TN={val_m['TN']} (F1={val_m['F1']}, AUC={val_m['decision_auc']})", flush=True)
    print(f"[Visual PatchCore] Test: TP={test_m['TP']} FN={test_m['FN']} FP={test_m['FP']} TN={test_m['TN']} (F1={test_m['F1']}, AUC={test_m['decision_auc']})", flush=True)
    print(f"  Test by size: {test_m['by_size']}", flush=True)
    print(f"  Test by kind: {test_m['by_kind']}", flush=True)
    print(f"[Visual PatchCore] Stained healthy (no dent): FP={stain_fp}/{len(stain_idx)}, TN={stain_tn}/{len(stain_idx)} "
          f"(score/cut median={stain_m['score_over_cutoff_median']}x)", flush=True)

    # Sensor noise sweep on Visual PatchCore test images (Gaussian sigma in [0, 1] sRGB)
    rng = np.random.default_rng(12345)
    base_noise = rng.standard_normal(imgs.shape, dtype=np.float32)
    noise_sweep = []
    for sigma in (0.0, 0.01, 0.02, 0.04, 0.08, 0.12):
        corrupted = np.clip(imgs + sigma * base_noise, 0.0, 1.0)
        sc = pc.score(corrupted, batch_size=32)
        tm = eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut)
        noise_sweep.append({"sigma_srgb": sigma, "test": tm})
        print(f"  [Visual Noise sigma={sigma:.2f}] TP={tm['TP']} FN={tm['FN']} FP={tm['FP']} TN={tm['TN']} F1={tm['F1']}", flush=True)

    # Brightness drift sweep on Visual PatchCore
    bright_sweep = []
    for gain in (0.5, 0.75, 1.0, 1.25, 1.5):
        corrupted = np.clip(imgs * gain, 0.0, 1.0)
        sc = pc.score(corrupted, batch_size=32)
        tm = eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut)
        bright_sweep.append({"gain": gain, "test": tm})
        print(f"  [Visual Gain {gain:.2f}x] TP={tm['TP']} FN={tm['FN']} FP={tm['FP']} TN={tm['TN']} F1={tm['F1']}", flush=True)

    out = {
        "bank_shape": list(bank_shape),
        "val": val_m,
        "test": test_m,
        "stained_healthy": stain_m,
        "noise_sweep": noise_sweep,
        "brightness_sweep": bright_sweep,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "visual_patchcore_results.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "visual_patchcore_maps.npz", scores=scores, maps=maps, cutoff=cut)
    print(f"Saved visual_patchcore_results.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
