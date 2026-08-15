#!/usr/bin/env python3
"""4-method 2D top-down comparison grid, with the ROBOT PATH drawn.

One panel per method (MonoGlass3D | GlassRecon | GK-pinhole | GK-360). Each GT
glass cell is GREEN if that method ever covered it (persistently), PURPLE if it
was missed. A non-GT cell with a PERSISTENT wrong prediction is RED. Everything
else is light gray. Self-corrected (transient) spill is NOT drawn. Only
glass_killer methods get eviction credit (--expel-win); baselines get none.
The robot trajectory (from the frame poses) is overlaid as a black line with a
green start dot and red end dot.

Cell colors:  green = GT detected   purple = GT missed
              red   = misplaced (persistent wrong)   gray = background

Usage:
  conda run -n da2 python make_topdown_compare.py --root <scene_test> \
      --mg3d-dir .../preds_mg3d --gr-dir .../preds_gr \
      --gk-pinhole-dir .../preds_gk_pinhole --gk360-dir .../preds_gk_360 \
      [--pred-world-frame] [--res 1.0] [--expel-win 5]
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parent))
from annotate_gt import discover_frames, viewer_to_world
from eval_occupancy import keys_of, sample_gt_quads

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--res", type=float, default=1.0)
ap.add_argument("--frame-stride", type=int, default=2)
ap.add_argument("--max-r", type=float, default=10.0, help="Only count preds within this range of the robot.")
ap.add_argument("--expel-win", type=int, default=5, help="glass_killer voxels re-seen within this window "
                "count as self-corrected (not drawn). Baselines always 0.")
ap.add_argument("--pred-world-frame", action="store_true",
                help="Prediction PLYs already in world frame (per-frame global tracker export).")
ap.add_argument("--mg3d-dir", default=None)
ap.add_argument("--gr-dir", default=None)
ap.add_argument("--gk-pinhole-dir", default=None)
ap.add_argument("--gk360-dir", default=None)
args = ap.parse_args()

ROOT = Path(args.root)
OUT = Path(args.out) if args.out else (ROOT / "gts" / "occupancy_grids")
OUT.mkdir(parents=True, exist_ok=True)
RES = args.res

# (label, dir, suffix, world_frame, expel_win) — baselines never get eviction credit
METHODS = [
    ("MonoGlass3D",  args.mg3d_dir,       "pred_glass",       False, 0),
    ("GlassRecon",   args.gr_dir,         "glassrecon_glass", False, 0),
    ("GK-pinhole",   args.gk_pinhole_dir, "glasskiller_glass", args.pred_world_frame, args.expel_win),
    ("GK-360",       args.gk360_dir,      "glasskiller_glass", args.pred_world_frame, args.expel_win),
]


def cell2(xy):
    return np.floor(xy / RES).astype(np.int64)


def main():
    gt = json.loads((ROOT / "gts" / "gt_planes.json").read_text())["planes"]
    gt_pts, _ = sample_gt_quads(gt) if isinstance(sample_gt_quads(gt), tuple) else (sample_gt_quads(gt), None)
    frames = discover_frames(ROOT)[::max(1, args.frame_stride)]
    bad_fp = ROOT / "gts" / "bad_frames.json"
    bad = set(json.loads(bad_fp.read_text()).get("bad_frames", [])) if bad_fp.exists() else set()
    frames = [f for f in frames if f["fid"] not in bad]

    # GT cells (2D top-down) + robot path
    gt_cells = set(map(tuple, cell2(gt_pts[:, :2])))
    path = np.array([viewer_to_world(np.zeros((1, 3)), *f["pose"])[0] for f in frames])

    # accumulate each method's predicted cells with first/last inference index
    method_cells = {}
    for label, pdir, suffix, wf, win in METHODS:
        if not pdir:
            method_cells[label] = (None, win)
            continue
        pdir = Path(pdir)
        acc = {}
        inf = -1
        for f in frames:
            pf = pdir / f"{f['fid']:06d}_{suffix}.ply"
            if not pf.exists():
                continue
            pp = np.asarray(o3d.io.read_point_cloud(str(pf)).points)
            if not len(pp):
                continue
            inf += 1
            w = pp if wf else viewer_to_world(pp, *f["pose"])
            T = viewer_to_world(np.zeros((1, 3)), *f["pose"])[0]
            w = w[np.linalg.norm(w - T, axis=1) <= args.max_r]
            for c in set(map(tuple, cell2(w[:, :2]))):
                e = acc.get(c)
                if e is None: acc[c] = [inf, inf]
                else: e[1] = inf
        method_cells[label] = (acc, win)

    # bounds (union of GT, path, all preds)
    allc = set(gt_cells)
    allc.update(map(tuple, cell2(path[:, :2])))
    for label, (acc, _) in method_cells.items():
        if acc: allc.update(acc.keys())
    ci = np.array(sorted(allc))
    i0, j0 = ci.min(0) - 1
    i1, j1 = ci.max(0) + 2
    W, H = i1 - i0, j1 - j0

    # colors: 0 gray bg, 1 green detected, 2 purple missed, 3 red misplaced
    CMAP = ListedColormap([(0.86, 0.86, 0.88), (0.20, 0.80, 0.30),
                           (0.60, 0.20, 0.80), (0.90, 0.15, 0.15)])
    # panels: a GT reference first, then only the methods actually provided
    panels = [("GT", None, None, None, None)] + [m for m in METHODS if m[1]]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.6), squeeze=False)
    axes = axes[0]
    for ax, (label, _, _, _, _) in zip(axes, panels):
        if label == "GT":                            # GT reference: all glass cells green
            grid = np.zeros((H, W), np.uint8)
            for c in gt_cells:
                grid[c[1] - j0, c[0] - i0] = 1
            ax.imshow(grid, origin="lower", cmap=CMAP, vmin=0, vmax=3,
                      extent=[i0 * RES, i1 * RES, j0 * RES, j1 * RES], interpolation="nearest")
            ax.plot(path[:, 0], path[:, 1], "-", color="black", lw=1.2, alpha=0.8, label="robot path")
            ax.plot(path[0, 0], path[0, 1], "o", color="lime", ms=8, mec="k", label="start")
            ax.plot(path[-1, 0], path[-1, 1], "s", color="red", ms=8, mec="k", label="end")
            ax.set_title(f"GT glass  ({len(gt_cells)} cells @ {RES:g} m)", fontsize=10)
            ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
            ax.legend(fontsize=8, loc="best")
            continue
        acc, win = method_cells[label]
        grid = np.zeros((H, W), np.uint8)
        n_det = n_miss = n_mis = 0
        if acc is not None:
            persist = {c for c, (f0, f1) in acc.items() if (f1 - f0) >= win}
            for c in gt_cells:                       # GT cells: detected (green) vs missed (purple)
                x, y = c[0] - i0, c[1] - j0
                if c in persist:
                    grid[y, x] = 1; n_det += 1
                else:
                    grid[y, x] = 2; n_miss += 1
            for c in persist - gt_cells:             # persistent wrong (red)
                x, y = c[0] - i0, c[1] - j0
                grid[y, x] = 3; n_mis += 1
        else:                                        # method not provided -> all GT purple
            for c in gt_cells:
                x, y = c[0] - i0, c[1] - j0; grid[y, x] = 2; n_miss += 1
        ax.imshow(grid, origin="lower", cmap=CMAP, vmin=0, vmax=3,
                  extent=[i0 * RES, i1 * RES, j0 * RES, j1 * RES], interpolation="nearest")
        # ROBOT PATH overlay
        ax.plot(path[:, 0], path[:, 1], "-", color="black", lw=1.2, alpha=0.8, label="robot path")
        ax.plot(path[0, 0], path[0, 1], "o", color="lime", ms=8, mec="k", label="start")
        ax.plot(path[-1, 0], path[-1, 1], "s", color="red", ms=8, mec="k", label="end")
        ax.set_title(f"{label}\ngreen {n_det}/{n_det+n_miss} GT  |  red {n_mis} misplaced", fontsize=10)
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.suptitle(f"{ROOT.name}  top-down @ {RES:g} m   "
                 "(green=GT detected  purple=GT missed  red=misplaced persistent  black=robot path)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fp = OUT / f"topdown_compare_{RES:g}m.png"
    fig.savefig(fp, dpi=120); plt.close(fig)
    print(f"saved -> {fp}")


if __name__ == "__main__":
    main()
