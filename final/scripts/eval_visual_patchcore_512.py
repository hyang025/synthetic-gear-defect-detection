"""Evaluate Plain Visual PatchCore at 512x512 (~12.9 um/px, ~8 px per 0.10 mm cavity) on the direct-view capstone gear dataset."""
import json
from pathlib import Path
import sys
import time

import numpy as np

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import PatchCoreWRN50
from eval_visual_patchcore import eval_split
from unified_evaluation import add_wilson, val_zero_fp_cutoff_vis

VIS_DIR = CAPSTONE / "final/results/visual_dataset_512"
OUT_DIR = CAPSTONE / "final/results"


def main():
    t0 = time.perf_counter()
    imgs = np.load(VIS_DIR / "visual_512.npz")["images_01"]  # (227, 512, 512, 3)
    records = json.loads((VIS_DIR / "records.json").read_text())

    train_idx = [r["idx"] for r in records if r["role"] == "healthy_train"]
    # 105 images x 4096 patches = 430,080 patches -> 1.2% coreset = 5,161 memory patches
    pc = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.012, num_neighbors=9, seed=42)
    bank_shape = pc.fit(imgs[train_idx])
    print(f"Visual PatchCore 512x512 bank: {list(bank_shape)}", flush=True)

    scores, maps = pc.score(imgs, batch_size=8, return_maps=True)

    val_m = eval_split(scores, records, "damaged_val", "healthy_val", cutoff=None)
    cut_f1 = val_m["cutoff"]
    cut_0fp = val_zero_fp_cutoff_vis(scores, records)
    test_f1 = add_wilson(eval_split(scores, records, "damaged_test", "healthy_test", cutoff=cut_f1))
    test_0fp = add_wilson(eval_split(scores, records, "damaged_test", "healthy_test", cutoff=cut_0fp))

    stain_idx = [r["idx"] for r in records if r["role"] == "stained_healthy_test"]
    stain_s = np.array([scores[i] for i in stain_idx])
    stain_fp_f1 = int((stain_s > cut_f1).sum())
    stain_fp_0fp = int((stain_s > cut_0fp).sum())

    print(f"[Visual PatchCore 512] Val F1-cut:  TP={val_m['TP']} FN={val_m['FN']} FP={val_m['FP']} TN={val_m['TN']} (F1={val_m['F1']}, AUC={val_m['decision_auc']})", flush=True)
    print(f"[Visual PatchCore 512] Test F1-cut: TP={test_f1['TP']} FN={test_f1['FN']} FP={test_f1['FP']} TN={test_f1['TN']} (F1={test_f1['F1']}, AUC={test_f1['decision_auc']})", flush=True)
    print(f"[Visual PatchCore 512] Test 0FP-cut:TP={test_0fp['TP']} FN={test_0fp['FN']} FP={test_0fp['FP']} TN={test_0fp['TN']} (F1={test_0fp['F1']})", flush=True)
    print(f"  Test 0FP by size: {test_0fp['by_size']}", flush=True)
    print(f"  Test 0FP by kind: {test_0fp['by_kind']}", flush=True)
    print(f"[Visual PatchCore 512] Stained healthy (no dent): FP={stain_fp_f1}/17 (F1-cut), FP={stain_fp_0fp}/17 (0FP-val cut) | "
          f"median/0FP-cut={np.median(stain_s)/cut_0fp:.2f}x", flush=True)

    # Brightness drift sweep at 0FP cutoff
    bright_sweep = []
    for gain in (0.5, 0.75, 1.0, 1.25, 1.5):
        corr = np.clip(imgs * gain, 0.0, 1.0)
        sc = pc.score(corr, batch_size=8)
        tm0 = eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_0fp)
        tmf = eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_f1)
        bright_sweep.append({"gain": gain, "test_0fp": tm0, "test_f1": tmf})
        print(f"  [Visual 512 Gain {gain:.2f}x] 0FP-cut: TP={tm0['TP']} FP={tm0['FP']} | F1-cut: TP={tmf['TP']} FP={tmf['FP']}", flush=True)

    out = {
        "resolution": 512,
        "fov_mm": 6.6,
        "um_per_px": round(6600.0 / 512.0, 2),
        "bank_shape": list(bank_shape),
        "val": val_m,
        "test_f1_cut": test_f1,
        "test_0fp_cut": test_0fp,
        "stained_healthy": {
            "total": len(stain_idx),
            "FP_f1_cut": stain_fp_f1,
            "TN_f1_cut": len(stain_idx) - stain_fp_f1,
            "FP_0fp_cut": stain_fp_0fp,
            "TN_0fp_cut": len(stain_idx) - stain_fp_0fp,
            "median_over_0fp_cut": round(float(np.median(stain_s) / cut_0fp), 3),
        },
        "brightness_sweep": bright_sweep,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "visual_patchcore_512_results.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "visual_patchcore_512_maps.npz", scores=scores, maps=maps, cut_f1=cut_f1, cut_0fp=cut_0fp)
    print(f"Saved visual_patchcore_512_results.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
