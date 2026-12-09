"""Evaluate LISA-screen PatchCore at full 512x512 resolution (matching Visual PatchCore's 512x512 input)."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
sys.path.insert(0, str(CAPSTONE / "final/scripts"))
from run_lisa_comparison_and_robustness import PatchCoreWRN50, decision_metrics
from unified_evaluation import add_wilson, val_zero_fp_cutoff_lisa

OUT_DIR = CAPSTONE / "final/results"


def main():
    t0 = time.perf_counter()
    vec = np.load(CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz")
    data = {k: vec[k] for k in vec.files}
    imgs_u8 = np.load(OUT_DIR / "sequence_512_sqrt_u8.npy", mmap_mode="r")

    # Fit on healthy_a (stride 4 = 480 frames covering full 360 deg -> 1.96M patches;
    # random-subsample 200k patches then greedy k-center coreset to 5,000 memory patches)
    ha_rows = np.flatnonzero(data["case"] == "healthy_a")[::4]
    pc = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.025, num_neighbors=9, seed=42)
    print(f"Extracting 512x512 patches from {len(ha_rows)} healthy_a frames...", flush=True)
    rng_np = np.random.default_rng(42)
    chunks_feat = []
    for i in range(0, len(ha_rows), 16):
        batch = imgs_u8[ha_rows[i:i + 16]].astype(np.float32) / 255.0
        f = pc.extract_patches(batch, batch_size=16).reshape(-1, 1536)
        # Keep ~10% random patches per batch -> ~200k candidate patches total
        idx = rng_np.choice(f.shape[0], size=max(1, f.shape[0] // 10), replace=False)
        chunks_feat.append(f[idx])
    cand = torch.cat(chunks_feat, dim=0)
    print(f"Running greedy k-center coreset on {cand.shape[0]} candidate patches -> 5000...", flush=True)
    with torch.inference_mode():
        n_total = cand.shape[0]
        n_select = 5000
        g = torch.Generator(device=pc.device).manual_seed(42)
        proj = torch.randn((1536, 128), generator=g, device=pc.device) / (128 ** 0.5)
        cand_gpu = cand.to(pc.device)
        z = cand_gpu @ proj
        selected = [int(torch.randint(0, n_total, (1,), generator=g, device=pc.device).item())]
        min_d = torch.cdist(z, z[selected[0]:selected[0] + 1]).squeeze(1)
        for _ in range(1, n_select):
            idx = int(torch.argmax(min_d).item())
            selected.append(idx)
            d = torch.cdist(z, z[idx:idx + 1]).squeeze(1)
            min_d = torch.minimum(min_d, d)
        pc.memory_bank = cand_gpu[selected].contiguous()
        del cand_gpu, z, min_d, proj
        torch.cuda.empty_cache()
    print(f"512x512 LISA-Screen PatchCore bank: {list(pc.memory_bank.shape)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Score all validation and test rows (skip healthy_a)
    eval_mask = (data["case"] == "healthy_b") | (data["role"] == "train") | (data["role"] == "test")
    eval_rows = np.flatnonzero(eval_mask)
    scores = np.zeros(len(data["case"]), dtype=np.float32)
    for i in range(0, len(eval_rows), 16):
        rows_b = eval_rows[i:i + 16]
        batch = imgs_u8[rows_b].astype(np.float32) / 255.0
        scores[rows_b] = pc.score(batch, batch_size=16)
        if (i + 16) % 640 == 0 or i + 16 >= len(eval_rows):
            print(f"Scored {min(i+16, len(eval_rows))}/{len(eval_rows)} frames ({time.perf_counter()-t0:.1f}s)", flush=True)

    val_f1 = decision_metrics(scores, data, "train", 0, 17, cutoff=None)
    cut_f1 = val_f1["cutoff"]
    cut_0fp = val_zero_fp_cutoff_lisa(scores, data)
    test_f1 = add_wilson(decision_metrics(scores, data, "test", 18, 34, cutoff=cut_f1))
    test_0fp = add_wilson(decision_metrics(scores, data, "test", 18, 34, cutoff=cut_0fp))

    print(f"[LISA-Screen PatchCore 512] Val F1-cut:  TP={val_f1['TP']} FN={val_f1['FN']} FP={val_f1['FP']} TN={val_f1['TN']} (F1={val_f1['F1']}, AUC={val_f1['decision_auc']})", flush=True)
    print(f"[LISA-Screen PatchCore 512] Test F1-cut: TP={test_f1['TP']} FN={test_f1['FN']} FP={test_f1['FP']} TN={test_f1['TN']} (F1={test_f1['F1']}, AUC={test_f1['decision_auc']})", flush=True)
    print(f"[LISA-Screen PatchCore 512] Test 0FP-cut:TP={test_0fp['TP']} FN={test_0fp['FN']} FP={test_0fp['FP']} TN={test_0fp['TN']} (F1={test_0fp['F1']})", flush=True)
    print(f"  Test 0FP by size: {test_0fp['by_size']}", flush=True)

    out = {
        "resolution": 512,
        "bank_shape": list(pc.memory_bank.shape),
        "val_f1": val_f1,
        "test_f1": test_f1,
        "test_0fp": test_0fp,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "lisa_patchcore_512_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved lisa_patchcore_512_results.json in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
