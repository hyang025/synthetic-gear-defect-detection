"""Build one FreeCAD gear with 4 intermediate rectangular slot angles (15, 30, 60, 75 deg) on the crown,
matching rect_medium (0.35 x 0.10 x 0.08 mm) to complete a full 0..90 deg sweep in 15 deg steps.
"""
import json
import math
from pathlib import Path
import sys

import FreeCAD as App

PROJECT = Path("/home/yang/machine_learning/projects/capstone/mitsuba")
OUT_DIR = Path("/home/yang/machine_learning/projects/capstone/final/models/rect_extra_angles")
sys.path.insert(0, str(PROJECT / "collector"))
sys.path.insert(0, "/home/yang/machine_learning/projects/capstone/final/scripts")
from prototype_build import surface_point, export_obj
from build_rect_gears import make_oriented_box

V = App.Vector

GEAR = {
    "id": "rect_med_extra",
    "length_mm": 0.35,
    "width_mm": 0.10,
    "depth_mm": 0.08,
    "defects": [
        {"id": "RM_C15", "tooth": 5,  "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 15},
        {"id": "RM_C30", "tooth": 11, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 30},
        {"id": "RM_C60", "tooth": 18, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 60},
        {"id": "RM_C75", "tooth": 25, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 75},
    ],
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parameters = json.loads((PROJECT / "gear/model_parameters.json").read_text())
    source = PROJECT / "gear/model/large_gear.FCStd"
    doc = App.openDocument(str(source))
    original = doc.getObject("LargeGear").Shape.copy()

    damaged = original.copy()
    records = []
    L, W, D = GEAR["length_mm"], GEAR["width_mm"], GEAR["depth_mm"]
    for spec in GEAR["defects"]:
        point, normal, tangent, across = surface_point(original, parameters, spec)
        cutter = make_oriented_box(point, normal, tangent, across, L, W, D, spec["angle_deg"])
        damaged = damaged.cut(cutter, 1e-7).removeSplitter()
        probe = point - normal * (D * 0.5)
        inside = damaged.isInside(probe, 1e-7, True)
        print(f"  {spec['id']} (angle={spec['angle_deg']}deg): cut_ok={not inside}", flush=True)
        if inside:
            raise RuntimeError(f"Cut failed for {spec['id']}")
        records.append({
            **spec,
            "length_mm": L, "width_mm": W, "depth_mm": D,
            "diameter_mm": round(math.sqrt(4.0 * L * W / math.pi), 4),
            "surface_point_mm": list(point), "surface_normal": list(normal),
            "along_tangent": list(tangent), "across_tangent": list(across),
        })
    if not damaged.isValid():
        damaged.fix(1e-7, 1e-7, 1e-4)
    folder = OUT_DIR / GEAR["id"]
    folder.mkdir(parents=True, exist_ok=True)
    mesh_path = folder / "damaged_gear.obj"
    counts = export_obj(damaged, mesh_path)
    rec = {
        "id": GEAR["id"], "defects": records, "mesh": str(mesh_path),
        "mesh_counts": counts, "valid_solid": bool(damaged.isValid()),
        "removed_volume_mm3": float(original.Volume - damaged.Volume),
    }
    (OUT_DIR / "models.json").write_text(json.dumps({"gears": [rec]}, indent=2) + "\n")
    App.closeDocument(doc.Name)
    print(f"Saved {GEAR['id']}: {counts}", flush=True)


main()
