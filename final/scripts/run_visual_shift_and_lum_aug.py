"""Test two key properties for Visual PatchCore (512x512):
1) Position/translation shift invariance (0, 8, 16, 32 px shifts = 0.1 to 0.4 mm camera shift) on clean model.
2) Luminance-augmented training: add brightness-varied healthy images (0.5x, 0.75x, 1.0x, 1.25x, 1.5x)
   to the healthy memory bank and test how much illumination-drift robustness it gains (and any clean/stain tradeoff).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import shift as nd_shift
import torch

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import PatchCoreWRN50
from eval_visual_patchcore import eval_split
from unified_evaluation import add_wilson, val_zero_fp_cutoff_vis

VIS_DIR = CAPSTONE / "final/results/visual_dataset_512"
OUT_DIR = CAPSTONE / "final/results"


def shift_rgb(imgs, dx_px):
    if dx_px == 0:
        return imgs
    out = np.zeros_like(imgs)
    if dx_px > 0:
        out[:, :, dx_px:, :] = imgs[:, :, :-dx_px, :]
        out[:, :, :dx_px, :] = imgs[:, :, :1, :] # edge pad so no artificial black border
    return out


def fit_coreset_from_batches(pc, img_batches, n_select=5161, seed=42):
    rng_np = np.random.default_rng(seed)
    chunks = []
    for arr in img_batches:
        f = pc.extract_patches(arr, batch_size=8).reshape(-1, 1536)
        # Keep up to ~150k candidate patches total across all augmented batches
        keep = max(1, int(round(f.shape[0] * min(1.0, 180000.0 / (len(img_batches) * f.shape[0])))))
        idx = rng_np.choice(f.shape[0], size=keep, replace=False) if keep < f.shape[0] else np.arange(f.shape[0])
        chunks.append(f[idx])
    cand = torch.cat(chunks, dim=0)
    with torch.inference_mode():
        n_total = cand.shape[0]
        g = torch.Generator(device=pc.device).manual_seed(seed)
        proj = torch.randn((1536, 128), generator=g, device=pc.device) / (128 ** 0.5)
        cand_gpu = cand.to(pc.device)
        z = cand_gpu @ proj
        selected = [int(torch.randint(0, n_total, (1,), generator=g, device=pc.device).item())]
        min_d = torch.cdist(z, z[selected[0]:selected[0] + 1]).squeeze(1)
        for _ in range(1, min(n_select, n_total)):
            idx = int(torch.argmax(min_d).item())
            selected.append(idx)
            d = torch.cdist(z, z[idx:idx + 1]).squeeze(1)
            min_d = torch.minimum(min_d, d)
        pc.memory_bank = cand_gpu[selected].contiguous()
        del cand_gpu, z, min_d, proj
        torch.cuda.empty_cache()
    return list(pc.memory_bank.shape)


def main():
    t0 = time.perf_counter()
    imgs = np.load(VIS_DIR / "visual_512.npz")["images_01"]
    records = json.loads((VIS_DIR / "records.json").read_text())
    train_idx = [r["idx"] for r in records if r["role"] == "healthy_train"]
    train_imgs = imgs[train_idx]

    # --- Part 1: Clean Visual PatchCore under 2D pixel shift (testing CNN + patch-memory position invariance) ---
    pc_clean = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.012, num_neighbors=9, seed=42)
    pc_clean.fit(train_imgs, batch_size=8)
    s_clean = pc_clean.score(imgs, batch_size=8)
    cut_clean_0fp = val_zero_fp_cutoff_vis(s_clean, records)
    cut_clean_f1 = eval_split(s_clean, records, "damaged_val", "healthy_val", cutoff=None)["cutoff"]

    shift_results = []
    print("=== Visual PatchCore 512x512: 2D Pixel Shift Invariance ===", flush=True)
    for dx in (0, 8, 16, 32, 48):
        mm = round(dx * 6.6 / 512.0, 3)
        sh_imgs = shift_rgb(imgs, dx)
        sc = pc_clean.score(sh_imgs, batch_size=8)
        m0 = add_wilson(eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_clean_0fp))
        mf = add_wilson(eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_clean_f1))
        shift_results.append({"shift_px": dx, "shift_mm": mm, "test_0fp": m0, "test_f1": mf})
        print(f"  [Shift {dx:2d}px / {mm:.3f}mm] 0FP-cut: TP={m0['TP']:2d} FN={m0['FN']:2d} FP={m0['FP']:2d} TN={m0['TN']:2d} AUC={m0['decision_auc']:.3f}", flush=True)

    # --- Part 2: Luminance-augmented Visual PatchCore (train on 0.5x, 0.75x, 1.0x, 1.25x, 1.5x healthy images) ---
    print("=== Visual PatchCore 512x512: Luminance-Augmented Training ===", flush=True)
    pc_aug = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.012, num_neighbors=9, seed=42)
    aug_gains = (0.5, 0.75, 1.0, 1.25, 1.5)
    # Use 1 representative pass per tooth (35 teeth) x 5 gains = 175 images -> coreset to 5,161 patches (same bank size!)
    aug_batches = [np.clip(train_imgs * g, 0.0, 1.0) for g in aug_gains]
    bank_shape = fit_coreset_from_batches(pc_aug, aug_batches, n_select=5161, seed=42)
    print(f"  Luminance-augmented bank: {bank_shape}", flush=True)

    s_aug_clean = pc_aug.score(imgs, batch_size=8)
    val_aug_f1 = eval_split(s_aug_clean, records, "damaged_val", "healthy_val", cutoff=None)
    cut_aug_0fp = val_zero_fp_cutoff_vis(s_aug_clean, records)
    cut_aug_f1 = val_aug_f1["cutoff"]
    test_aug_0fp = add_wilson(eval_split(s_aug_clean, records, "damaged_test", "healthy_test", cutoff=cut_aug_0fp))
    test_aug_f1 = add_wilson(eval_split(s_aug_clean, records, "damaged_test", "healthy_test", cutoff=cut_aug_f1))
    print(f"  [Lum-Aug Clean] Test 0FP-cut: TP={test_aug_0fp['TP']} FN={test_aug_0fp['FN']} FP={test_aug_0fp['FP']} TN={test_aug_0fp['TN']} (AUC={test_aug_0fp['decision_auc']})", flush=True)

    # Stained healthy test under luminance-augmented Visual PatchCore
    stain_idx = [r["idx"] for r in records if r["role"] == "stained_healthy_test"]
    st_s = np.array([s_aug_clean[i] for i in stain_idx])
    st_fp_0fp = int((st_s > cut_aug_0fp).sum())
    print(f"  [Lum-Aug Stained] FP={st_fp_0fp}/17 (0FP-cut)", flush=True)

    # Brightness drift sweep on luminance-augmented Visual PatchCore (including unseen 0.6x, 1.35x, 1.75x!)
    lum_sweep = []
    for gain in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75):
        corr = np.clip(imgs * gain, 0.0, 1.0)
        sc = pc_aug.score(corr, batch_size=8)
        m0 = add_wilson(eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_aug_0fp))
        mf = add_wilson(eval_split(sc, records, "damaged_test", "healthy_test", cutoff=cut_aug_f1))
        lum_sweep.append({"gain": gain, "test_0fp": m0, "test_f1": mf})
        print(f"  [Lum-Aug Gain {gain:4.2f}x] 0FP-cut: TP={m0['TP']:2d} FN={m0['FN']:2d} FP={m0['FP']:2d} TN={m0['TN']:2d} AUC={m0['decision_auc']:.3f}", flush=True)

    out = {
        "clean_shift_invariance": shift_results,
        "lum_aug_bank_shape": bank_shape,
        "lum_aug_gains": list(aug_gains),
        "lum_aug_clean_0fp": test_aug_0fp,
        "lum_aug_clean_f1": test_aug_f1,
        "lum_aug_stained_fp_0fp": st_fp_0fp,
        "lum_aug_brightness_sweep": lum_sweep,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "visual_shift_and_lum_aug.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved visual_shift_and_lum_aug.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
