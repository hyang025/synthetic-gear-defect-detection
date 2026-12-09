"""Render LISA frames for the 4 intermediate rectangular crown angles (15, 30, 60, 75 deg)."""
import copy
import json
from pathlib import Path
import sys
import time

import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_rgb")

PROJECT = Path("/home/yang/machine_learning/projects/capstone/mitsuba")
CAPSTONE = PROJECT.parent
sys.path.insert(0, str(PROJECT / "healthy"))
sys.path.insert(0, str(PROJECT / "gear"))
sys.path.insert(0, str(PROJECT / "collector"))

from prototype_capture import crossing_angle
from rotation import setup
from sequence_capture import window_indices
from three_dents import trace_frame
from knn_vectors import angle_bins


def main():
    t0 = time.perf_counter()
    source = PROJECT / "outputs/patchcore_prototype_25mm"
    reference = json.loads((source / "manifest.json").read_text())
    trace, geometry = reference["trace_config"], reference["geometry"]
    tooth_count = json.loads((PROJECT / "gear/model_parameters.json").read_text())["supplied"]["tooth_count"]
    frames_per_rev = 1920
    step = 360.0 / frames_per_rev
    pitch = 360.0 / tooth_count

    bin_idx, bin_count = angle_bins(trace, 40.0, 2.0)
    inside = bin_idx >= 0
    valid_idx = bin_idx[inside]

    gear = json.loads((CAPSTONE / "final/models/rect_extra_angles/models.json").read_text())["gears"][0]
    cfg = copy.deepcopy(trace)
    cfg["mesh"] = gear["mesh"]
    scene, bsdf, _, _ = setup(cfg)

    out_binned, out_totals = [], []
    meta = {k: [] for k in ("case", "index", "angle_deg", "segment", "label", "defect_id", "kind", "rect_angle_deg")}

    print(f"Rendering LISA for {gear['id']} (4 angles: 15, 30, 60, 75 deg)...", flush=True)
    seed_base = 80000000
    for d in gear["defects"]:
        center = crossing_angle(d, geometry, tooth_count)
        win = window_indices(center, step, 1.5, frames_per_rev)
        for idx in win.tolist():
            angle = idx * step
            seed = seed_base + idx * trace["sampling"]["batches"]
            film, _, _ = trace_frame(scene, bsdf, trace, geometry, angle, seed)
            flat = film.astype(np.float64).ravel()
            tot = float(flat.sum())
            b = np.bincount(valid_idx, weights=flat[inside], minlength=bin_count * bin_count).astype(np.float32)
            in_hit = abs((angle - center + 180) % 360 - 180) <= 0.4 + 1e-9
            out_binned.append(b)
            out_totals.append(tot)
            meta["case"].append(gear["id"])
            meta["index"].append(int(idx))
            meta["angle_deg"].append(float(angle))
            meta["segment"].append(int(angle // pitch))
            meta["label"].append(1 if in_hit else 0)
            meta["defect_id"].append(d["id"])
            meta["kind"].append(d["kind"])
            meta["rect_angle_deg"].append(float(d["angle_deg"]))
        print(f"  Finished {d['id']} ({d['angle_deg']}deg) [{time.perf_counter()-t0:.1f}s]", flush=True)

    out_path = CAPSTONE / "final/results/lisa_rect_extra_angles.npz"
    np.savez_compressed(
        out_path,
        binned=np.stack(out_binned, axis=0),
        total=np.asarray(out_totals, dtype=np.float64),
        **{k: np.asarray(v) for k, v in meta.items()},
    )
    print(f"Saved {len(out_binned)} frames to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
