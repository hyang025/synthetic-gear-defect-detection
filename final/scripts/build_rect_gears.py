"""Build two gears with rectangular slot/scratch cuts at 0, 45, and 90 degrees relative to tooth tangent.

Run with FreeCAD 1.1.3 AppImage / extracted python:
  /home/yang/machine_learning/projects/capstone/mitsuba/.tools/freecad-1.1.3/usr/bin/freecadcmd build_rect_gears.py
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import FreeCAD as App
import MeshPart
import Part

PROJECT = Path("/home/yang/machine_learning/projects/capstone/mitsuba")
OUT_DIR = Path("/home/yang/machine_learning/projects/capstone/final/models/rect_defects")
sys.path.insert(0, str(PROJECT / "collector"))
from prototype_build import surface_point, export_obj, normalized, digest

V = App.Vector

GEARS = [
    {
        "id": "rect_small",
        "length_mm": 0.20,
        "width_mm": 0.06,
        "depth_mm": 0.06,
        "defects": [
            {"id": "RS_C00", "tooth": 3, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 0},
            {"id": "RS_C45", "tooth": 9, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 45},
            {"id": "RS_C90", "tooth": 15, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 90},
            {"id": "RS_E00", "tooth": 21, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 0},
            {"id": "RS_E45", "tooth": 27, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 45},
            {"id": "RS_E90", "tooth": 32, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 90},
        ],
    },
    {
        "id": "rect_medium",
        "length_mm": 0.35,
        "width_mm": 0.10,
        "depth_mm": 0.08,
        "defects": [
            {"id": "RM_C00", "tooth": 3, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 0},
            {"id": "RM_C45", "tooth": 9, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 45},
            {"id": "RM_C90", "tooth": 15, "kind": "crown", "side": 0, "radial_fraction": 0.50, "angle_deg": 90},
            {"id": "RM_E00", "tooth": 21, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 0},
            {"id": "RM_E45", "tooth": 27, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 45},
            {"id": "RM_E90", "tooth": 32, "kind": "top_edge", "side": 1, "radial_fraction": 0.50, "angle_deg": 90},
        ],
    },
]


def make_oriented_box(point, normal, tangent, across, length, width, depth, angle_deg):
    """Build an oriented rectangular cutter centered at `point`, cutting `depth` into `-normal`."""
    phi = math.radians(angle_deg)
    u = normalized(tangent * math.cos(phi) + across * math.sin(phi))
    v = normalized(across * math.cos(phi) - tangent * math.sin(phi))
    w = normalized(normal)
    # Height above surface = 0.20 mm so it clears curvature cleanly; below surface = depth
    z_up = 0.20
    z_tot = depth + z_up
    # Base corner in local (u, v, w) frame
    origin = point - u * (length / 2.0) - v * (width / 2.0) - w * depth
    box = Part.makeBox(length, width, z_tot)
    # Build transform matrix from local axes (u, v, w) and origin
    mat = App.Matrix(
        u.x, v.x, w.x, origin.x,
        u.y, v.y, w.y, origin.y,
        u.z, v.z, w.z, origin.z,
        0.0, 0.0, 0.0, 1.0,
    )
    box.transformShape(mat, True)
    return box


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parameters = json.loads((PROJECT / "gear/model_parameters.json").read_text())
    source = PROJECT / "gear/model/large_gear.FCStd"
    doc = App.openDocument(str(source))
    original = doc.getObject("LargeGear").Shape.copy()
    all_records = []

    for gear in GEARS:
        print(f"Building {gear['id']}...", flush=True)
        damaged = original.copy()
        records = []
        L, W, D = gear["length_mm"], gear["width_mm"], gear["depth_mm"]
        for spec in gear["defects"]:
            point, normal, tangent, across = surface_point(original, parameters, spec)
            cutter = make_oriented_box(point, normal, tangent, across, L, W, D, spec["angle_deg"])
            damaged = damaged.cut(cutter, 1e-7).removeSplitter()
            probe = point - normal * (D * 0.5)
            inside = damaged.isInside(probe, 1e-7, True)
            print(f"  {spec['id']} (angle={spec['angle_deg']}deg, {spec['kind']}): cut_ok={not inside}", flush=True)
            if inside:
                raise RuntimeError(f"Cut failed for {spec['id']}")
            records.append({
                **spec,
                "length_mm": L,
                "width_mm": W,
                "depth_mm": D,
                "diameter_mm": round(math.sqrt(4.0 * L * W / math.pi), 4),
                "surface_point_mm": list(point),
                "surface_normal": list(normal),
                "along_tangent": list(tangent),
                "across_tangent": list(across),
            })
        if not damaged.isValid():
            damaged.fix(1e-7, 1e-7, 1e-4)
        folder = OUT_DIR / gear["id"]
        folder.mkdir(parents=True, exist_ok=True)
        mesh_path = folder / "damaged_gear.obj"
        counts = export_obj(damaged, mesh_path)
        rec = {
            "id": gear["id"],
            "defects": records,
            "mesh": str(mesh_path),
            "mesh_counts": counts,
            "valid_solid": bool(damaged.isValid()),
            "removed_volume_mm3": float(original.Volume - damaged.Volume),
        }
        (folder / "defects.json").write_text(json.dumps(rec, indent=2) + "\n")
        all_records.append(rec)
        print(f"Saved {gear['id']}: {counts}, vol_removed={rec['removed_volume_mm3']:.6f} mm3", flush=True)

    App.closeDocument(doc.Name)
    (OUT_DIR / "models.json").write_text(json.dumps({"gears": all_records}, indent=2) + "\n")
    print("All rectangular gears built.", flush=True)


main()
