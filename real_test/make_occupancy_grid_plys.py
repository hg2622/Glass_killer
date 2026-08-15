#!/usr/bin/env python3
"""Voxel-grid visualization PLYs: for each resolution (0.5 / 1 / 2 m) save
  gt_grid_<res>.ply          all GT glass voxels as WHITE cubes
  <method>_<res>.ply         each method's predicted voxels as cubes, colored:
                               GREEN  = covers a GT glass voxel
                               RED    = air spill (free space)
                               ORANGE = ground spill (floor level)
                               BLUE-GRAY = on a real (non-ground) obstacle ("fine")
Voxels are drawn as cube-surface point samples so they read as blocks in CloudCompare.
World frame == scene_world.ply / gt_planes.ply.

Usage: conda run -n da2 python make_occupancy_grid_plys.py
"""
from pathlib import Path
import sys
import json

import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parent))
from annotate_gt import discover_frames, viewer_to_world
from eval_occupancy import keys_of, centers_of, member, sample_gt_quads

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--root", default="/home/all/MonoGlass3D/monoglass_output")
_ap.add_argument("--out", default=None)
_ap.add_argument("--res", type=float, nargs="+", default=[0.5, 1.0, 2.0])
_ap.add_argument("--mg3d-dir", default=None, help="Flat dir with NNNNNN_pred_glass.ply (default: frame dirs)")
_ap.add_argument("--gr-dir", default="/home/all/GlassRecon/output")
_ap.add_argument("--gk-dir", default="/home/all/MonoGlass3D/gk_preds")
_ap.add_argument("--frame-stride", type=int, default=1)
_ap.add_argument("--simple", action="store_true",
                 help="Two-color mode: GREEN = pred voxel on GT glass, RED = wrong. "
                      "No scene clouds loaded (fast, low memory).")
_ap.add_argument("--expel-win", type=int, default=0,
                 help="With --simple: wrong voxels the method stops predicting within this many "
                      "inference frames are drawn ORANGE (transient, self-corrected) instead of RED.")
_args = _ap.parse_args()

RESOLUTIONS = list(_args.res)
MAX_R = 10.0

ROOT = Path(_args.root)
OUT = Path(_args.out) if _args.out else (ROOT / "gts" / "occupancy_grids")
METHODS = [
    ("monoglass3d", Path(_args.mg3d_dir) if _args.mg3d_dir else None, "pred_glass"),
    ("glassrecon", Path(_args.gr_dir), "glassrecon_glass"),
    ("glasskiller", Path(_args.gk_dir), "glasskiller_glass"),
]

COL_GT = (235, 235, 235)
COL_HIT = (60, 220, 80)
COL_AIR = (255, 60, 60)
COL_GND = (255, 150, 30)
COL_OBST = (110, 120, 160)


def cube_points(centers, res, n=5):
    """Cube-surface point samples for each voxel center. (K,3) -> (K*~6n^2, 3)."""
    if len(centers) == 0:
        return np.empty((0, 3), np.float32)
    h = res / 2.0
    g = np.linspace(-h, h, n)
    a, b = np.meshgrid(g, g)
    a = a.ravel(); b = b.ravel()
    hh = np.full_like(a, h)
    faces = np.concatenate([
        np.stack([a, b, hh], 1), np.stack([a, b, -hh], 1),
        np.stack([a, hh, b], 1), np.stack([a, -hh, b], 1),
        np.stack([hh, a, b], 1), np.stack([-hh, a, b], 1),
    ])  # (6n^2, 3)
    return (centers[:, None, :] + faces[None, :, :]).reshape(-1, 3).astype(np.float32)


def write_ply(path, xyz, rgb):
    n = len(xyz)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.loads((ROOT / "gts" / "gt_planes.json").read_text())["planes"]
    gt_pts = sample_gt_quads(gt)
    frames = discover_frames(ROOT)[::max(1, _args.frame_stride)]
    bad_fp = ROOT / "gts" / "bad_frames.json"
    bad = set(json.loads(bad_fp.read_text()).get("bad_frames", [])) if bad_fp.exists() else set()
    frames = [f for f in frames if f["fid"] not in bad]

    obst_keys = {res: set() for res in RESOLUTIONS}
    ground_z = -1e9
    if not _args.simple:
        # scene occupancy: STREAMED (never hold all clouds -- dense captures OOM otherwise).
        z_samples = []
        rng = np.random.default_rng(0)
        for i, f in enumerate(frames):
            pc = np.asarray(o3d.io.read_point_cloud(str(f["cloud"])).points)
            if len(pc) == 0:
                continue
            key5 = np.floor(pc / 0.05).astype(np.int64)
            _, ui = np.unique(key5, axis=0, return_index=True)
            pc = pc[ui]
            w = viewer_to_world(pc, *f["pose"]).astype(np.float32)
            for res in RESOLUTIONS:
                obst_keys[res].update(np.unique(keys_of(w, res)).tolist())
            z_samples.append(rng.choice(w[:, 2], size=min(3000, len(w)), replace=False))
            if i % 300 == 0:
                print(f"  scene pass {i}/{len(frames)}")
        ground_z = float(np.percentile(np.concatenate(z_samples), 5))
        print(f"{len(frames)} frames, ground_z={ground_z:.2f}")

    # per-method union of predicted voxels (within 10 m of the robot per frame)
    pred_keys_all = {}
    for name, pdir, suffix in METHODS:
        acc = {res: {} for res in RESOLUTIONS}   # key -> [first_inf, last_inf]
        inf_i = -1
        for f in frames:
            base = pdir if pdir else f["cloud"].parent
            pf = base / f"{f['fid']:06d}_{suffix}.ply"
            if not pf.exists():
                continue
            pp = np.asarray(o3d.io.read_point_cloud(str(pf)).points)
            if not len(pp):
                continue
            inf_i += 1
            w = viewer_to_world(pp, *f["pose"])
            T = viewer_to_world(np.zeros((1, 3)), *f["pose"])[0]
            w = w[np.linalg.norm(w - T, axis=1) <= MAX_R]
            for res in RESOLUTIONS:
                for k in np.unique(keys_of(w, res)).tolist():
                    e = acc[res].get(k)
                    if e is None: acc[res][k] = [inf_i, inf_i]
                    else: e[1] = inf_i
        pred_keys_all[name] = acc

    for res in RESOLUTIONS:
        tag = f"{res:g}m"
        glass_sorted = np.sort(np.unique(keys_of(gt_pts, res)))
        obst_sorted = np.sort(np.array(sorted(obst_keys[res]), np.int64))

        # GT grid
        gc = centers_of(glass_sorted, res)
        pts = cube_points(gc, res)
        write_ply(OUT / f"gt_grid_{tag}.ply", pts,
                  np.tile(np.array([COL_GT], np.uint8), (len(pts), 1)))
        print(f"gt_grid_{tag}.ply: {len(glass_sorted)} voxels")

        for name, _, _ in [(m[0], 0, 0) for m in METHODS]:
            kd = pred_keys_all[name][res]
            keys = np.array(sorted(kd), np.int64)
            if len(keys) == 0:
                continue
            C = centers_of(keys, res)
            is_glass = member(glass_sorted, keys)
            colors = np.zeros((len(keys), 3), np.uint8)
            if _args.simple:
                colors[is_glass] = COL_HIT                  # right = green
                if _args.expel_win > 0:
                    persist = np.array([kd[int(k)][1] - kd[int(k)][0] >= _args.expel_win
                                        for k in keys], bool)
                    colors[~is_glass & persist] = COL_AIR       # persistent wrong = red
                    colors[~is_glass & ~persist] = COL_GND      # transient (self-corrected) = orange
                    print(f"{name}_{tag}.ply: {len(keys)} voxels (right={int(is_glass.sum())} "
                          f"persistent-wrong={int((~is_glass & persist).sum())} "
                          f"transient-wrong={int((~is_glass & ~persist).sum())})")
                else:
                    colors[~is_glass] = COL_AIR                 # wrong = red
                    print(f"{name}_{tag}.ply: {len(keys)} voxels "
                          f"(right={int(is_glass.sum())} wrong={int((~is_glass).sum())})")
            else:
                is_obst = member(obst_sorted, keys)
                is_ground = C[:, 2] < ground_z + 0.25
                colors[is_glass] = COL_HIT
                colors[~is_glass & is_ground] = COL_GND
                colors[~is_glass & ~is_ground & is_obst] = COL_OBST
                colors[~is_glass & ~is_ground & ~is_obst] = COL_AIR
                print(f"{name}_{tag}.ply: {len(keys)} voxels "
                      f"(hit={int(is_glass.sum())} air={int((~is_glass & ~is_ground & ~is_obst).sum())} "
                      f"ground={int((~is_glass & is_ground).sum())} on-obst={int((~is_glass & ~is_ground & is_obst).sum())})")
            pts = cube_points(C, res)
            rgb = np.repeat(colors, pts.shape[0] // len(keys), axis=0)
            write_ply(OUT / f"{name}_{tag}.ply", pts, rgb)

    print(f"\n-> {OUT}/")


if __name__ == "__main__":
    main()
