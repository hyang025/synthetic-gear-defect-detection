"""Fair apples-to-apples comparison of LISA PCA/KNN vs LISA-screen PatchCore + fast robustness sweeps.

Runs on sequence_0p1875_25mm (identical split, identical 128x128 screen images, identical decision-level F1 cutoff rule).
"""
import glob
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torchvision.models import wide_resnet50_2

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
VEC_PATH = CAPSTONE / "mitsuba/outputs/knn_pca_25mm/vectors.npz"
IMG_PATH = CAPSTONE / "final/results/sequence_128.npz"
OUT_DIR = CAPSTONE / "final/results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def angle_bins_128(half_range=40.0, step=2.0, width_mm=150.0, focal_mm=50.0):
    pixels = 128
    pos = (np.arange(pixels) + 0.5) / pixels * width_mm - width_mm / 2.0
    ang = np.degrees(np.arctan(pos / focal_mm))
    count = int(round(2 * half_range / step))
    col = np.floor((ang + half_range) / step).astype(int)
    col[(col < 0) | (col >= count)] = -1
    v, u = np.meshgrid(col, col, indexing="ij")
    idx = np.where((u >= 0) & (v >= 0), v * count + u, -1).ravel()
    return idx, count


def images_to_angular_vectors(images, bin_idx, count):
    """Convert (N, 128, 128) linear images to (N, count*count) binned + total."""
    inside = bin_idx >= 0
    valid_idx = bin_idx[inside]
    n = images.shape[0]
    flat = images.reshape(n, -1).astype(np.float64)
    totals = flat.sum(axis=1)
    binned = np.zeros((n, count * count), dtype=np.float32)
    for i in range(n):
        binned[i] = np.bincount(valid_idx, weights=flat[i, inside], minlength=count * count)
    return binned, totals


def avg_neighbor_pairs(arr, cases, indices):
    """Average each frame with the next frame within the same case when consecutive."""
    out = arr.copy()
    n = len(cases)
    for i in range(n - 1):
        if cases[i] == cases[i + 1] and indices[i + 1] == indices[i] + 1:
            out[i] = 0.5 * (arr[i] + arr[i + 1])
    return out


def decision_metrics(scores, data, role_pos, seg_lo, seg_hi, cutoff=None):
    """Compute cavity-level TP/FN and healthy-tooth-level FP/TN."""
    pos_mask = (data["role"] == role_pos) & (data["label"] == 1)
    pos_keys = np.char.add(np.char.add(data["case"][pos_mask], ":"), data["defect_id"][pos_mask])
    pos_scores = scores[pos_mask]
    cav_max = {}
    cav_meta = {}
    pos_rows = np.flatnonzero(pos_mask)
    for r, k, s in zip(pos_rows, pos_keys, pos_scores):
        k = str(k)
        if k not in cav_max or s > cav_max[k]:
            cav_max[k] = float(s)
            cav_meta[k] = {"kind": str(data["kind"][r]), "diameter_mm": float(data["diameter_mm"][r])}

    neg_mask = (data["case"] == "healthy_b") & (data["segment"] >= seg_lo) & (data["segment"] <= seg_hi)
    neg_segs = data["segment"][neg_mask]
    neg_scores = scores[neg_mask]
    tooth_max = {}
    for seg, s in zip(neg_segs, neg_scores):
        seg = int(seg)
        if seg not in tooth_max or s > tooth_max[seg]:
            tooth_max[seg] = float(s)

    p_vals = np.array(list(cav_max.values()))
    n_vals = np.array(list(tooth_max.values()))
    auc_dec = float(roc_auc_score(np.r_[np.ones(len(p_vals)), np.zeros(len(n_vals))], np.r_[p_vals, n_vals]))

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
    missed = sorted([k for k, v in cav_max.items() if v <= cutoff])
    flagged = sorted([s for s, v in tooth_max.items() if v > cutoff])
    by_size = {}
    for k, v in cav_max.items():
        d = f"{cav_meta[k]['diameter_mm']:.2f}"
        by_size.setdefault(d, {"caught": 0, "total": 0})
        by_size[d]["total"] += 1
        if v > cutoff:
            by_size[d]["caught"] += 1
    return {
        "cutoff": float(cutoff),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "F1": round(f1, 4),
        "decision_auc": round(auc_dec, 4),
        "missed": missed,
        "flagged_teeth": flagged,
        "by_size": by_size,
    }


def eval_lisa_pca_knn(binned, totals, data, pca_fit=None, nn_fit=None, cutoff=None):
    """Run LISA PCA(5) + KNN(3) with sqrt + 2-frame averaging."""
    share = binned / np.maximum(totals[:, None], 1e-12)
    x = np.sqrt(np.maximum(share, 0.0)).astype(np.float32)
    x_avg = avg_neighbor_pairs(x, data["case"], data["index"])
    if pca_fit is None:
        mem_mask = data["case"] == "healthy_a"
        pca_fit = PCA(n_components=5, svd_solver="full").fit(x_avg[mem_mask])
        z_mem = pca_fit.transform(x_avg[mem_mask])
        nn_fit = NearestNeighbors(n_neighbors=3).fit(z_mem)
    z = pca_fit.transform(x_avg)
    dists, _ = nn_fit.kneighbors(z)
    scores = dists.mean(axis=1)
    if cutoff is None:
        val = decision_metrics(scores, data, "train", 0, 17, cutoff=None)
        cutoff = val["cutoff"]
    else:
        val = decision_metrics(scores, data, "train", 0, 17, cutoff=cutoff)
    test = decision_metrics(scores, data, "test", 18, 34, cutoff=cutoff)
    return val, test, scores, pca_fit, nn_fit, cutoff


class PatchCoreWRN50:
    def __init__(self, device="cuda:0", coreset_ratio=0.01, num_neighbors=9, seed=42):
        self.device = torch.device(device)
        self.coreset_ratio = coreset_ratio
        self.num_neighbors = num_neighbors
        self.seed = seed
        model = wide_resnet50_2(weights=None)
        st_files = glob.glob("/home/yang/.cache/huggingface/hub/models--timm--wide_resnet50_2.racm_in1k/snapshots/*/*.safetensors")
        state = load_file(st_files[0])
        missing, _ = model.load_state_dict(state, strict=False)
        assert len(missing) == 0, f"Missing keys: {missing}"
        self.backbone = model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        self.memory_bank = None

    @torch.inference_mode()
    def extract_patches(self, imgs_01, batch_size=64):
        outs = []
        n = len(imgs_01)
        for i in range(0, n, batch_size):
            x = torch.from_numpy(imgs_01[i:i + batch_size]).to(self.device, dtype=torch.float32)
            if x.ndim == 3:
                x = x[:, None].repeat(1, 3, 1, 1)
            elif x.ndim == 4 and x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            x = (x - self.mean) / self.std
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            f2 = self.backbone.layer2(x)
            f3 = self.backbone.layer3(f2)
            f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
            f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            feat = torch.cat([f2, f3], dim=1)
            feat = feat.permute(0, 2, 3, 1).reshape(feat.shape[0], -1, feat.shape[1])
            outs.append(feat.cpu())
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def fit(self, train_imgs_01, batch_size=16):
        feats = self.extract_patches(train_imgs_01, batch_size=batch_size).reshape(-1, 1536)
        n_total = feats.shape[0]
        n_select = max(1, int(round(n_total * self.coreset_ratio)))
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        proj = torch.randn((1536, 128), generator=rng, device=self.device) / (128 ** 0.5)
        feats_gpu = feats.to(self.device)
        z = feats_gpu @ proj
        selected = [int(torch.randint(0, n_total, (1,), generator=rng, device=self.device).item())]
        min_dists = torch.cdist(z, z[selected[0]:selected[0] + 1]).squeeze(1)
        for _ in range(1, n_select):
            idx = int(torch.argmax(min_dists).item())
            selected.append(idx)
            d = torch.cdist(z, z[idx:idx + 1]).squeeze(1)
            min_dists = torch.minimum(min_dists, d)
        self.memory_bank = feats_gpu[selected].contiguous()
        del feats_gpu, z, min_dists, proj
        torch.cuda.empty_cache()
        return self.memory_bank.shape

    @torch.inference_mode()
    def score(self, imgs_01, batch_size=16, return_maps=False):
        feats = self.extract_patches(imgs_01, batch_size=batch_size)
        n = feats.shape[0]
        scores = np.zeros(n, dtype=np.float32)
        grid_side = int(round(feats.shape[1] ** 0.5))
        maps = np.zeros((n, grid_side, grid_side), dtype=np.float32) if return_maps else None
        bank = self.memory_bank
        for i in range(0, n, batch_size):
            f = feats[i:i + batch_size].to(self.device)
            B, P, D = f.shape
            d = torch.cdist(f.reshape(-1, D), bank)
            vals, _ = torch.topk(d, k=self.num_neighbors, largest=False, dim=1)
            vals = vals.reshape(B, P, self.num_neighbors)
            patch_d = vals[:, :, 0]
            max_idx = torch.argmax(patch_d, dim=1)
            top_k = vals[torch.arange(B, device=self.device), max_idx, :]
            w = 1.0 - torch.softmax(top_k, dim=1)[:, 0]
            img_score = w * top_k[:, 0]
            scores[i:i + B] = img_score.cpu().numpy()
            if return_maps:
                maps[i:i + B] = patch_d.reshape(B, grid_side, grid_side).cpu().numpy()
        return (scores, maps) if return_maps else scores


def prep_patchcore_images(raw_imgs, mode, ref_scale=None, avg2=False, cases=None, indices=None):
    x = np.maximum(raw_imgs.astype(np.float32), 0.0)
    if mode == "sqrt_fixed":
        y = np.sqrt(x)
        if ref_scale is None:
            ref_scale = float(np.percentile(y, 99.9))
        y = np.clip(y / max(ref_scale, 1e-12), 0.0, 1.0)
    elif mode == "sqrt_norm":
        totals = x.reshape(len(x), -1).sum(axis=1, keepdims=True)
        share = x / np.maximum(totals[:, :, None], 1e-12)
        y = np.sqrt(share)
        if ref_scale is None:
            ref_scale = float(np.percentile(y, 99.9))
        y = np.clip(y / max(ref_scale, 1e-12), 0.0, 1.0)
    elif mode == "histeq":
        y = np.zeros_like(x)
        for i in range(len(x)):
            flat = x[i].ravel()
            order = np.argsort(flat, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float32)
            ranks[order] = np.linspace(0.0, 1.0, len(flat), dtype=np.float32)
            y[i] = ranks.reshape(x[i].shape)
        ref_scale = 1.0
    else:
        raise ValueError(mode)
    if avg2:
        y = avg_neighbor_pairs(y, cases, indices)
    return y, ref_scale


def shift_images(imgs, shift_px):
    if shift_px == 0:
        return imgs
    out = np.zeros_like(imgs)
    if shift_px > 0:
        out[:, :, shift_px:] = imgs[:, :, :-shift_px]
    else:
        out[:, :, :shift_px] = imgs[:, :, -shift_px:]
    return out


def main():
    t0 = time.perf_counter()
    vec = np.load(VEC_PATH)
    data = {k: vec[k] for k in vec.files}
    imgs = np.load(IMG_PATH)["images"]
    assert len(imgs) == len(data["case"]), f"Mismatch: {len(imgs)} vs {len(data['case'])}"

    val_orig, test_orig, _, _, _, _ = eval_lisa_pca_knn(data["binned"], data["total"], data)
    print(f"[LISA 512 orig] Val: TP={val_orig['TP']} FN={val_orig['FN']} FP={val_orig['FP']} TN={val_orig['TN']} | "
          f"Test: TP={test_orig['TP']} FN={test_orig['FN']} FP={test_orig['FP']} TN={test_orig['TN']}", flush=True)

    bin_idx, bin_count = angle_bins_128()
    binned_128, totals_128 = images_to_angular_vectors(imgs, bin_idx, bin_count)
    val_128, test_128, lisa_scores_clean, pca_fit, nn_fit, lisa_cut = eval_lisa_pca_knn(binned_128, totals_128, data)
    print(f"[LISA 128 clean] Val: TP={val_128['TP']} FN={val_128['FN']} FP={val_128['FP']} TN={val_128['TN']} | "
          f"Test: TP={test_128['TP']} FN={test_128['FN']} FP={test_128['FP']} TN={test_128['TN']}", flush=True)

    train_mask = data["case"] == "healthy_a"
    pc_variants = {}
    best_key, best_val_f1 = None, -1.0
    best_pc_obj = None
    for mode in ("sqrt_fixed", "sqrt_norm", "histeq"):
        for avg2 in (False, True):
            key = f"{mode}_avg{int(avg2)}"
            ts = time.perf_counter()
            train_y, ref_scale = prep_patchcore_images(imgs[train_mask], mode, ref_scale=None, avg2=avg2,
                                                       cases=data["case"][train_mask], indices=data["index"][train_mask])
            all_y, _ = prep_patchcore_images(imgs, mode, ref_scale=ref_scale, avg2=avg2,
                                             cases=data["case"], indices=data["index"])
            pc = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.01, num_neighbors=9, seed=42)
            bank_shape = pc.fit(train_y)
            pc_scores = pc.score(all_y)
            val_m = decision_metrics(pc_scores, data, "train", 0, 17, cutoff=None)
            test_m = decision_metrics(pc_scores, data, "test", 18, 34, cutoff=val_m["cutoff"])
            pc_variants[key] = {"mode": mode, "avg2": avg2, "ref_scale": ref_scale,
                                "bank_shape": list(bank_shape), "val": val_m, "test": test_m,
                                "seconds": round(time.perf_counter() - ts, 1)}
            print(f"[PatchCore {key}] Val: TP={val_m['TP']} FN={val_m['FN']} FP={val_m['FP']} TN={val_m['TN']} (F1={val_m['F1']}) | "
                  f"Test: TP={test_m['TP']} FN={test_m['FN']} FP={test_m['FP']} TN={test_m['TN']} (F1={test_m['F1']}) [{pc_variants[key]['seconds']}s]", flush=True)
            if val_m["F1"] > best_val_f1:
                best_val_f1 = val_m["F1"]
                best_key = key
                best_pc_obj = (pc, mode, avg2, ref_scale, val_m["cutoff"])

    print(f"--> Selected best LISA-screen PatchCore on validation: {best_key} (Val F1={best_val_f1})", flush=True)
    pc_best, pc_mode, pc_avg2, pc_scale, pc_cut = best_pc_obj
    all_y_best, _ = prep_patchcore_images(imgs, pc_mode, ref_scale=pc_scale, avg2=pc_avg2,
                                          cases=data["case"], indices=data["index"])
    pc_scores_clean, pc_maps_clean = pc_best.score(all_y_best, return_maps=True)

    pc_fixed = PatchCoreWRN50(device="cuda:0", coreset_ratio=0.01, num_neighbors=9, seed=42)
    train_yf, scale_f = prep_patchcore_images(imgs[train_mask], "sqrt_fixed", ref_scale=None, avg2=pc_avg2,
                                              cases=data["case"][train_mask], indices=data["index"][train_mask])
    pc_fixed.fit(train_yf)
    all_yf, _ = prep_patchcore_images(imgs, "sqrt_fixed", ref_scale=scale_f, avg2=pc_avg2,
                                      cases=data["case"], indices=data["index"])
    val_f = decision_metrics(pc_fixed.score(all_yf), data, "train", 0, 17, cutoff=None)
    cut_f = val_f["cutoff"]

    mean_pix = float(imgs[train_mask].mean())
    rng = np.random.default_rng(12345)
    base_noise = rng.standard_normal(imgs.shape, dtype=np.float32)

    robustness = {"sensor_noise": [], "brightness_drift": [], "angular_shift": []}

    for level in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
        corrupted = np.maximum(imgs + (level * mean_pix) * base_noise, 0.0)
        b_c, t_c = images_to_angular_vectors(corrupted, bin_idx, bin_count)
        _, lisa_t, _, _, _, _ = eval_lisa_pca_knn(b_c, t_c, data, pca_fit=pca_fit, nn_fit=nn_fit, cutoff=lisa_cut)
        y_c, _ = prep_patchcore_images(corrupted, pc_mode, ref_scale=pc_scale, avg2=pc_avg2,
                                       cases=data["case"], indices=data["index"])
        pc_t = decision_metrics(pc_best.score(y_c), data, "test", 18, 34, cutoff=pc_cut)
        robustness["sensor_noise"].append({"sigma_over_mean": level, "lisa": lisa_t, "patchcore": pc_t})
        print(f"[Noise {level:4.2f}x] LISA TP={lisa_t['TP']} FP={lisa_t['FP']} F1={lisa_t['F1']} | "
              f"PC TP={pc_t['TP']} FP={pc_t['FP']} F1={pc_t['F1']}", flush=True)

    for gain in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        corrupted = imgs * gain
        b_c, t_c = images_to_angular_vectors(corrupted, bin_idx, bin_count)
        _, lisa_t, _, _, _, _ = eval_lisa_pca_knn(b_c, t_c, data, pca_fit=pca_fit, nn_fit=nn_fit, cutoff=lisa_cut)
        y_c, _ = prep_patchcore_images(corrupted, pc_mode, ref_scale=pc_scale, avg2=pc_avg2,
                                       cases=data["case"], indices=data["index"])
        pc_t = decision_metrics(pc_best.score(y_c), data, "test", 18, 34, cutoff=pc_cut)
        y_cf, _ = prep_patchcore_images(corrupted, "sqrt_fixed", ref_scale=scale_f, avg2=pc_avg2,
                                        cases=data["case"], indices=data["index"])
        pcf_t = decision_metrics(pc_fixed.score(y_cf), data, "test", 18, 34, cutoff=cut_f)
        robustness["brightness_drift"].append({"gain": gain, "lisa": lisa_t, "patchcore_best": pc_t, "patchcore_fixed_gain": pcf_t})
        print(f"[Gain {gain:4.2f}x] LISA TP={lisa_t['TP']} FP={lisa_t['FP']} F1={lisa_t['F1']} | "
              f"PC({pc_mode}) TP={pc_t['TP']} FP={pc_t['FP']} | PC(fixed) TP={pcf_t['TP']} FP={pcf_t['FP']}", flush=True)

    for px in (0, 1, 2, 3, 4, 6):
        deg = round(float(np.degrees(np.arctan((px * 150.0 / 128.0) / 50.0))), 2)
        corrupted = shift_images(imgs, px)
        b_c, t_c = images_to_angular_vectors(corrupted, bin_idx, bin_count)
        _, lisa_t, _, _, _, _ = eval_lisa_pca_knn(b_c, t_c, data, pca_fit=pca_fit, nn_fit=nn_fit, cutoff=lisa_cut)
        y_c, _ = prep_patchcore_images(corrupted, pc_mode, ref_scale=pc_scale, avg2=pc_avg2,
                                       cases=data["case"], indices=data["index"])
        pc_t = decision_metrics(pc_best.score(y_c), data, "test", 18, 34, cutoff=pc_cut)
        robustness["angular_shift"].append({"shift_px": px, "shift_deg": deg, "lisa": lisa_t, "patchcore": pc_t})
        print(f"[Shift {px}px / {deg:4.2f}deg] LISA TP={lisa_t['TP']} FP={lisa_t['FP']} F1={lisa_t['F1']} | "
              f"PC TP={pc_t['TP']} FP={pc_t['FP']} F1={pc_t['F1']}", flush=True)

    summary = {
        "lisa_512_orig": {"val": val_orig, "test": test_orig},
        "lisa_128_clean": {"val": val_128, "test": test_128},
        "patchcore_variants": pc_variants,
        "patchcore_selected": best_key,
        "robustness": robustness,
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "lisa_vs_patchcore_robustness.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "lisa_pc_clean_scores.npz",
                        lisa_scores=lisa_scores_clean, pc_scores=pc_scores_clean, pc_maps=pc_maps_clean,
                        lisa_cut=lisa_cut, pc_cut=pc_cut)
    print(f"Saved all results in {summary['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
