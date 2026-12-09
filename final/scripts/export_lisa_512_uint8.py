"""Export sequence_0p1875_25mm raw 512x512 EXRs to uint8 sqrt_fixed NPY (exact same row order as vectors.npz)."""
import json
from pathlib import Path
import time
import mitsuba as mi
import numpy as np

CAPSTONE = Path("/home/yang/machine_learning/projects/capstone")
SOURCE = CAPSTONE / "mitsuba/outputs/sequence_0p1875_25mm"
OUT = CAPSTONE / "final/results/sequence_512_sqrt_u8.npy"


def main():
    t0 = time.perf_counter()
    manifest = json.loads((SOURCE / "capture_manifest.json").read_text())
    mi.set_variant("scalar_rgb")
    frames = sorted(manifest["frames"], key=lambda f: (f["case"], f["index"]))
    # First pass on 200 healthy_a frames to get fixed 99.9th percentile sqrt scale
    ha_frames = [f for f in frames if f["case"] == "healthy_a"][::10]
    samples = []
    for f in ha_frames:
        arr = np.asarray(mi.Bitmap(str(SOURCE / f["raw"])), dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        samples.append(np.sqrt(np.maximum(arr, 0.0)))
    ref_scale = float(np.percentile(np.stack(samples), 99.9))
    print(f"512x512 sqrt_fixed ref_scale={ref_scale:.6f}", flush=True)

    n = len(frames)
    out = np.empty((n, 512, 512), dtype=np.uint8)
    for i, f in enumerate(frames):
        arr = np.asarray(mi.Bitmap(str(SOURCE / f["raw"])), dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        y = np.clip(np.sqrt(np.maximum(arr, 0.0)) / max(ref_scale, 1e-12), 0.0, 1.0)
        out[i] = (y * 255.0 + 0.5).astype(np.uint8)
        if (i + 1) % 1000 == 0:
            print(f"Exported {i+1}/{n} ({time.perf_counter()-t0:.1f}s)", flush=True)
    np.save(OUT, out)
    print(f"Saved {out.shape} uint8 to {OUT} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
