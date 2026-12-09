"""Render LISA collector-screen sequences for:
1) Rectangular/oriented defects (rect_small & rect_medium at 0, 45, 90 deg on crown & top_edge)
2) Stained healthy test teeth (teeth 18-34, exact same oil/oxidation stain as Visual PatchCore, zero geometry change!)

Saves float32 128x128 screen images + 40x40 2-deg angular vectors directly to final/results/lisa_rect_and_stain.npz.
"""
import copy
import json
import math
from pathlib import Path
import sys
import time

import drjit as dr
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
from machining_marks import machining_material


def register_stain_texture():
    class StainReflectance(mi.Texture):
        def __init__(self, props):
            super().__init__(props)
            transform = props.get("to_model", mi.ScalarTransform4f().scale(1000))
            self.to_model = mi.Transform4f(np.asarray(transform.matrix, dtype=np.float32))
            self.base_refl = float(props.get("base_refl", 0.65))
            self.cx = float(props.get("cx_mm", 18.75))
            self.cy = float(props.get("cy_mm", 0.0))
            self.cz = float(props.get("cz_mm", 11.0))
            self.radius = float(props.get("radius_mm", 0.9))
            self.darken = float(props.get("darken", 0.40))

        def eval(self, si, active=True):
            p = self.to_model @ si.p
            d2 = (p.x - self.cx) ** 2 + (p.y - self.cy) ** 2 + (p.z - self.cz) ** 2
            w = dr.exp(-0.5 * d2 / (self.radius * self.radius))
            return mi.Color3f(self.base_refl * (1.0 - (1.0 - self.darken) * w))

        def eval_1(self, si, active=True):
            p = self.to_model @ si.p
            d2 = (p.x - self.cx) ** 2 + (p.y - self.cy) ** 2 + (p.z - self.cz) ** 2
            w = dr.exp(-0.5 * d2 / (self.radius * self.radius))
            return self.base_refl * (1.0 - (1.0 - self.darken) * w)

    mi.register_texture("stain_reflectance", lambda props: StainReflectance(props))


def stained_lisa_scene(healthy_mesh, gear_params, trace_cfg, stain):
    inverse = mi.ScalarTransform4f.scale(1000)
    base = {
        "type": "roughconductor",
        "material": "none",
        "distribution": trace_cfg["material"]["distribution"],
        "alpha": trace_cfg["material"]["alpha"],
        "specular_reflectance": {
            "type": "stain_reflectance",
            "to_model": inverse,
            "base_refl": float(trace_cfg["material"]["reflectance"]),
            "cx_mm": float(stain["cx_mm"]),
            "cy_mm": float(stain["cy_mm"]),
            "cz_mm": float(stain["cz_mm"]),
            "radius_mm": float(stain["radius_mm"]),
            "darken": float(stain["darken"]),
        },
    }
    mat = machining_material(gear_params)
    mat["bsdf_0"] = base
    mat["bsdf_1"]["bsdf"] = base
    mat["weight"]["to_model"] = inverse
    mat["bsdf_1"]["texture"]["to_model"] = inverse
    bsdf = mi.load_dict(mat)
    scene = mi.load_dict({
        "type": "scene",
        "gear": {
            "type": "obj", "filename": str(healthy_mesh),
            "to_world": mi.ScalarTransform4f.scale(0.001),
            "bsdf": bsdf,
        },
    })
    return scene, bsdf


def main():
    t0 = time.perf_counter()
    source = PROJECT / "outputs/patchcore_prototype_25mm"
    reference = json.loads((source / "manifest.json").read_text())
    trace = reference["trace_config"]
    geometry = reference["geometry"]
    gear_params = json.loads((PROJECT / "gear/model_parameters.json").read_text())
    tooth_count = gear_params["supplied"]["tooth_count"]
    frames_per_rev = 1920
    step = 360.0 / frames_per_rev
    pitch = 360.0 / tooth_count

    mi.set_variant(trace["variant"])
    register_stain_texture()

    # Exact 512x512 -> 40x40 2-deg bin index (matches knn_vectors.py)
    bin_idx, bin_count = angle_bins(trace, 40.0, 2.0)
    inside = bin_idx >= 0
    valid_idx = bin_idx[inside]

    out_imgs = []
    out_binned = []
    out_totals = []
    meta = {k: [] for k in ("group", "case", "index", "angle_deg", "segment", "label",
                            "defect_id", "kind", "rect_angle_deg", "length_mm", "width_mm", "depth_mm", "tooth")}

    def record_frame(film_512, group, case, index, angle, label, defect_id, kind, rect_ang, L, W, D, tooth):
        flat = film_512.astype(np.float64).ravel()
        tot = float(flat.sum())
        b = np.bincount(valid_idx, weights=flat[inside], minlength=bin_count * bin_count).astype(np.float32)
        im128 = film_512.astype(np.float32).reshape(128, 4, 128, 4).mean(axis=(1, 3))
        out_imgs.append(im128)
        out_binned.append(b)
        out_totals.append(tot)
        meta["group"].append(group)
        meta["case"].append(case)
        meta["index"].append(int(index))
        meta["angle_deg"].append(float(angle))
        meta["segment"].append(int(angle // pitch))
        meta["label"].append(int(label))
        meta["defect_id"].append(defect_id)
        meta["kind"].append(kind)
        meta["rect_angle_deg"].append(float(rect_ang))
        meta["length_mm"].append(float(L))
        meta["width_mm"].append(float(W))
        meta["depth_mm"].append(float(D))
        meta["tooth"].append(int(tooth))

    # 1. Render rectangular gears (rect_small & rect_medium)
    rect_models = json.loads((CAPSTONE / "final/models/rect_defects/models.json").read_text())["gears"]
    seed_base = 60000000
    for gi, gear in enumerate(rect_models):
        cfg = copy.deepcopy(trace)
        cfg["mesh"] = gear["mesh"]
        scene, bsdf, _, _ = setup(cfg)
        print(f"Rendering LISA for {gear['id']} ({len(gear['defects'])} defects)...", flush=True)
        for d in gear["defects"]:
            center = crossing_angle(d, geometry, tooth_count)
            win = window_indices(center, step, 1.5, frames_per_rev)
            for idx in win.tolist():
                angle = idx * step
                seed = seed_base + gi * 1000000 + idx * trace["sampling"]["batches"]
                film, _, _ = trace_frame(scene, bsdf, trace, geometry, angle, seed)
                in_hit = abs((angle - center + 180) % 360 - 180) <= 0.4 + 1e-9
                record_frame(film, "rect", gear["id"], idx, angle, 1 if in_hit else 0,
                             d["id"], d["kind"], d["angle_deg"], d["length_mm"], d["width_mm"], d["depth_mm"], d["tooth"])
        print(f"  Finished {gear['id']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Render stained healthy test teeth (teeth 18-34, exact same stain specs as Visual PatchCore!)
    stain_specs = json.loads((CAPSTONE / "final/results/visual_dataset/stain_specs.json").read_text())
    healthy_mesh = PROJECT / "gear/model/damage_test/healthy_control.obj"
    print(f"Rendering LISA for {len(stain_specs)} stained healthy teeth (no dent)...", flush=True)
    for si, stain in enumerate(stain_specs):
        tooth = stain["tooth"]
        scene, bsdf = stained_lisa_scene(healthy_mesh, gear_params, trace, stain)
        # Tooth crown crossing angle using stain center as surface point
        fake_def = {"tooth": tooth, "surface_point_mm": [stain["cx_mm"], stain["cy_mm"], stain["cz_mm"]]}
        center = crossing_angle(fake_def, geometry, tooth_count)
        win = window_indices(center, step, 1.5, frames_per_rev)
        for idx in win.tolist():
            angle = idx * step
            seed = 70000000 + si * 100000 + idx * trace["sampling"]["batches"]
            film, _, _ = trace_frame(scene, bsdf, trace, geometry, angle, seed)
            record_frame(film, "stained_healthy", f"stained_t{tooth}", idx, angle, 0,
                         "", "healthy_stained", 0.0, 0.0, 0.0, 0.0, tooth)
        if (si + 1) % 5 == 0 or si == len(stain_specs) - 1:
            print(f"  Stained teeth {si+1}/{len(stain_specs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_path = CAPSTONE / "final/results/lisa_rect_and_stain.npz"
    np.savez_compressed(
        out_path,
        images=np.stack(out_imgs, axis=0),
        binned=np.stack(out_binned, axis=0),
        total=np.asarray(out_totals, dtype=np.float64),
        **{k: np.asarray(v) for k, v in meta.items()},
    )
    print(f"Saved {len(out_imgs)} frames to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
