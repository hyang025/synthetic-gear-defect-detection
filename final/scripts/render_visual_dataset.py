"""Render direct-view camera dataset of the capstone 35-tooth gear meshes for Visual PatchCore + Staining test.

Uses the exact same capstone meshes and train/val/test split as LISA (no customer CAD).
Run with mitsuba .venv on GPU:
  CUDA_VISIBLE_DEVICES=1 /home/yang/machine_learning/projects/capstone/mitsuba/.venv/bin/python render_visual_dataset.py
"""
import json
import math
from pathlib import Path
import sys
import time

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image

mi.set_variant("cuda_ad_rgb")

PROJECT = Path("/home/yang/machine_learning/projects/capstone/mitsuba")
CAPSTONE = PROJECT.parent
OUT_DIR = CAPSTONE / "final/results/visual_dataset"
sys.path.insert(0, str(PROJECT / "gear"))
sys.path.insert(0, str(PROJECT / "healthy"))
from machining_marks import machining_material
from scene import resolve_geometry, unit

T = mi.ScalarTransform4f


class StainReflectance(mi.Texture):
    """Object-space smooth albedo stain (zero geometry or normal change)."""

    def __init__(self, props):
        super().__init__(props)
        transform = props.get("to_model", mi.ScalarTransform4f().scale(1000))
        self.to_model = mi.Transform4f(np.asarray(transform.matrix, dtype=np.float32))
        self.base_refl = float(props.get("base_refl", 0.65))
        self.cx = float(props.get("cx_mm", 18.75))
        self.cy = float(props.get("cy_mm", 0.0))
        self.cz = float(props.get("cz_mm", 11.0))
        self.radius = float(props.get("radius_mm", 0.9))
        self.darken = float(props.get("darken", 0.45))

    def eval(self, si, active=True):
        p = self.to_model @ si.p
        dx = p.x - self.cx
        dy = p.y - self.cy
        dz = p.z - self.cz
        d2 = dx * dx + dy * dy + dz * dz
        w = dr.exp(-0.5 * d2 / (self.radius * self.radius))
        refl = self.base_refl * (1.0 - (1.0 - self.darken) * w)
        return mi.Color3f(refl)

    def eval_1(self, si, active=True):
        p = self.to_model @ si.p
        dx = p.x - self.cx
        dy = p.y - self.cy
        dz = p.z - self.cz
        d2 = dx * dx + dy * dy + dz * dz
        w = dr.exp(-0.5 * d2 / (self.radius * self.radius))
        return self.base_refl * (1.0 - (1.0 - self.darken) * w)


mi.register_texture("stain_reflectance", lambda props: StainReflectance(props))


def build_bsdf(gear_params, angle_deg, stain=None):
    inverse = T.scale(1000) @ T.rotate([0, 0, 1], -angle_deg)
    if stain is None:
        refl = 0.65
    else:
        refl = {
            "type": "stain_reflectance",
            "to_model": inverse,
            "base_refl": 0.65,
            "cx_mm": float(stain["cx_mm"]),
            "cy_mm": float(stain["cy_mm"]),
            "cz_mm": float(stain["cz_mm"]),
            "radius_mm": float(stain["radius_mm"]),
            "darken": float(stain["darken"]),
        }
    base = {
        "type": "roughconductor",
        "material": "none",
        "distribution": "ggx",
        "alpha": 0.05,
        "specular_reflectance": refl,
    }
    res = machining_material(gear_params)
    res["bsdf_0"] = base
    res["bsdf_1"]["bsdf"] = base
    res["weight"]["to_model"] = inverse
    res["bsdf_1"]["texture"]["to_model"] = inverse
    return res


def render_tooth(mesh_path, gear_params, geom, angle_deg, seed, stain=None, res=256, spp=64):
    patch = np.asarray(geom["patch_m"])
    normal = np.asarray(geom["normal"])
    tangent = np.asarray(geom["line_tangent"])
    across = np.asarray(geom["across_tangent"])

    # Camera looking straight down along tooth normal from 60 mm away, 7.5 mm FOV (~29 um/px -> 0.10 mm dent = 3.4 px)
    cam_origin = patch + normal * 0.060
    # Off-axis white LED bar light (~22 deg off normal along across direction) + soft fill
    led_pos = patch + (normal * math.cos(math.radians(22)) + across * math.sin(math.radians(22))) * 0.055
    fill_pos = patch + (normal * math.cos(math.radians(35)) - across * math.sin(math.radians(35))) * 0.070

    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 4, "hide_emitters": True},
        "sensor": {
            "type": "orthographic",
            "to_world": T.look_at(origin=cam_origin.tolist(), target=patch.tolist(), up=tangent.tolist())
            @ T.scale(0.0038),  # half-width = 3.8 mm -> 7.6 mm x 7.6 mm FOV
            "sampler": {"type": "independent", "sample_count": spp},
            "film": {
                "type": "hdrfilm", "width": res, "height": res,
                "pixel_format": "rgb", "component_format": "float32",
                "rfilter": {"type": "box"},
            },
        },
        "gear": {
            "type": "obj", "filename": str(mesh_path),
            "to_world": T.rotate([0, 0, 1], angle_deg) @ T.scale(0.001),
            "bsdf": build_bsdf(gear_params, angle_deg, stain=stain),
        },
        "background": {"type": "constant", "radiance": 0.15},
        "led_bar": {
            "type": "rectangle",
            "to_world": T.look_at(origin=led_pos.tolist(), target=patch.tolist(), up=tangent.tolist())
            @ T.scale([0.020, 0.008, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": 0.0},
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 8.0}},
        },
        "fill_light": {
            "type": "rectangle",
            "to_world": T.look_at(origin=fill_pos.tolist(), target=patch.tolist(), up=tangent.tolist())
            @ T.scale([0.030, 0.030, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": 0.0},
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 1.8}},
        },
    })
    img = np.asarray(mi.render(scene, seed=seed), dtype=np.float32)
    return img


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "samples").mkdir(exist_ok=True)

    gear_params = json.loads((PROJECT / "gear/model_parameters.json").read_text())
    align_cfg = json.loads((PROJECT / "healthy/config.json").read_text())
    healthy_mesh = PROJECT / "gear/model/damage_test/healthy_control.obj"
    align_cfg["mesh_absolute"] = str(healthy_mesh)
    geom = resolve_geometry(align_cfg, gear_params)
    tooth_count = gear_params["supplied"]["tooth_count"]
    pitch = 360.0 / tooth_count

    # Nominal crown point in mm for tooth 0 (used to place stains cleanly on each stained healthy tooth)
    p0_mm = np.asarray(geom["patch_m"]) * 1000.0
    rng = np.random.default_rng(2026)

    cases_meta = json.loads((PROJECT / "outputs/sequence_0p1875_25mm/cases.json").read_text())["cases"]

    records = []
    images = []

    def add_render(role, case, tooth, mesh_path, seed, jitter_deg=0.0, defect_id="", kind="", diameter_mm=0.0, stain=None):
        angle_deg = -tooth * pitch + jitter_deg
        img = render_tooth(mesh_path, gear_params, geom, angle_deg, seed, stain=stain)
        images.append(img)
        records.append({
            "idx": len(records), "role": role, "case": case, "tooth": int(tooth),
            "angle_deg": float(angle_deg), "defect_id": defect_id, "kind": kind,
            "diameter_mm": float(diameter_mm), "stained": stain is not None,
        })

    # 1. Healthy train: 35 teeth x 3 seeds with realistic +-0.08 deg indexing jitter (105 frames)
    print("Rendering healthy train (105 frames)...", flush=True)
    for rep in range(3):
        for tooth in range(tooth_count):
            jit = float(rng.uniform(-0.08, 0.08))
            add_render("healthy_train", "healthy_a", tooth, healthy_mesh, seed=1000 + rep * 100 + tooth, jitter_deg=jit)

    # 2. Healthy val (teeth 0-17) & test (teeth 18-34)
    print("Rendering healthy val/test (35 frames)...", flush=True)
    for tooth in range(tooth_count):
        role = "healthy_val" if tooth <= 17 else "healthy_test"
        jit = float(rng.uniform(-0.08, 0.08))
        add_render(role, "healthy_b", tooth, healthy_mesh, seed=2000 + tooth, jitter_deg=jit)

    # 3. Validation cavities (40) & Test cavities (30) from exact same cases.json
    print("Rendering damaged val/test cavities...", flush=True)
    for c in cases_meta:
        if c["role"] not in ("train", "test"):
            continue
        vis_role = "damaged_val" if c["role"] == "train" else "damaged_test"
        mesh_path = PROJECT / c["mesh"]
        for d in c["defects"]:
            jit = float(rng.uniform(-0.08, 0.08))
            add_render(vis_role, c["case"], d["tooth"], mesh_path,
                       seed=3000 + len(records), jitter_deg=jit,
                       defect_id=d["id"], kind=d["kind"], diameter_mm=d["diameter_mm"])

    # 4. Stained healthy test teeth (teeth 18-34, NO geometric dent!)
    print("Rendering stained healthy test teeth (17 frames)...", flush=True)
    stain_specs = []
    for tooth in range(18, tooth_count):
        # Rotate tooth-0 nominal crown point to this tooth's object-space position
        ang = math.radians(tooth * pitch)
        ca, sa = math.cos(ang), math.sin(ang)
        cx = p0_mm[0] * ca - p0_mm[1] * sa
        cy = p0_mm[0] * sa + p0_mm[1] * ca
        cz = p0_mm[2]
        stain = {"tooth": tooth, "cx_mm": float(cx), "cy_mm": float(cy), "cz_mm": float(cz),
                 "radius_mm": 0.9, "darken": 0.40}
        stain_specs.append(stain)
        jit = float(rng.uniform(-0.08, 0.08))
        add_render("stained_healthy_test", "healthy_b_stained", tooth, healthy_mesh,
                   seed=4000 + tooth, jitter_deg=jit, stain=stain)

    arr = np.stack(images, axis=0)  # (N, 256, 256, 3) float32
    # Convert linear HDR to sRGB-like [0, 1] using fixed training 99.5th percentile gain
    train_arr = arr[:105]
    gain = float(np.percentile(train_arr, 99.5))
    arr_01 = np.clip(arr / max(gain, 1e-6), 0.0, 1.0) ** (1.0 / 2.2)

    np.savez_compressed(OUT_DIR / "visual_256.npz", images_01=arr_01.astype(np.float32), gain=gain)
    (OUT_DIR / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    (OUT_DIR / "stain_specs.json").write_text(json.dumps(stain_specs, indent=2) + "\n")

    # Save a few sample PNGs for visual inspection and figures
    for idx in (0, 105 + 18, len(records) - 17, len(records) - 18):
        rec = records[idx]
        im = Image.fromarray((arr_01[idx] * 255).astype(np.uint8))
        im.save(OUT_DIR / "samples" / f"{idx:03d}_{rec['role']}_{rec['case']}_t{rec['tooth']}.png")

    print(f"Done: {arr.shape} rendered in {time.perf_counter()-t0:.1f}s (gain={gain:.4f})", flush=True)


if __name__ == "__main__":
    main()
