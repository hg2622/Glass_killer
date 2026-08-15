#!/usr/bin/env python3
"""Occupancy-grid evaluation of per-frame glass-plane predictions against
annotated GT planes (gts/gt_planes.json), in the shared world frame.

For each resolution (0.2 / 0.5 / 1 / 2 m):
  * GT glass voxels  = voxelized GT plane rectangles
  * obstacle voxels  = voxelized union of all frames' lidar clouds
  * per frame, ray-trace from the robot position (360 rig -> full azimuth FOV)
    to every GT glass voxel: it is DIRECTLY VISIBLE if no obstacle voxel blocks
    the line of sight, evaluated at range caps 10 / 8 / 5 / 2 / 1 m.
  * coverage  = visible glass voxels that contain predicted glass points,
                accumulated over frames (sum covered / sum visible)
  * spill     = predicted voxels that are neither GT glass nor real obstacle:
                  - AIR    spill: free-space voxels
                  - GROUND spill: voxels at floor level (even if lidar-occupied --
                    a phantom wall on traversable floor blocks the robot)
                predicted voxels on non-ground obstacles are neutral ("fine").

Outputs a coverage table (resolution x distance) + accumulated spill table,
printed and saved to <root>/gts/occupancy_eval_<pred-suffix>.json.

Usage:
  conda run -n da2 python eval_occupancy.py \
      --root /home/all/MonoGlass3D/monoglass_output --pred-suffix pred_glass
  conda run -n da2 python eval_occupancy.py \
      --root /home/all/MonoGlass3D/monoglass_output \
      --pred-suffix glassrecon_glass --pred-dir /home/all/GlassRecon/output
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parent))
from annotate_gt import discover_frames, viewer_to_world

RESOLUTIONS = [0.2, 0.5, 1.0, 2.0]
DISTANCES = [1.0, 2.0, 5.0, 8.0, 10.0, 13.0]
OFF = 1 << 20  # voxel-key packing offset


def keys_of(pts, res):
    g = np.floor(np.asarray(pts, np.float64) / res).astype(np.int64)
    return (g[:, 0] + OFF) | ((g[:, 1] + OFF) << 21) | ((g[:, 2] + OFF) << 42)


def centers_of(keys, res):
    x = (keys & ((1 << 21) - 1)) - OFF
    y = ((keys >> 21) & ((1 << 21) - 1)) - OFF
    z = ((keys >> 42) & ((1 << 21) - 1)) - OFF
    return (np.stack([x, y, z], axis=1).astype(np.float64) + 0.5) * res


def member(sorted_arr, q):
    if len(sorted_arr) == 0:
        return np.zeros(len(q), bool)
    i = np.searchsorted(sorted_arr, q)
    i = np.minimum(i, len(sorted_arr) - 1)
    return sorted_arr[i] == q


def sample_gt_quads(gt_planes, step=0.05):
    """-> (pts, plane_idx): dense samples of every GT quad + which plane each came from."""
    pts, pidx = [], []
    for j, rec in enumerate(gt_planes):
        tl, tr, br, bl = [np.asarray(c, np.float64) for c in rec["corners_world"]]
        n_u = max(2, int(np.linalg.norm(tr - tl) / step))
        n_v = max(2, int(np.linalg.norm(bl - tl) / step))
        u = np.linspace(0, 1, n_u)[:, None, None]
        v = np.linspace(0, 1, n_v)[None, :, None]
        grid = (tl * (1 - u) + tr * u) * (1 - v) + (bl * (1 - u) + br * u) * v
        g = grid.reshape(-1, 3)
        pts.append(g)
        pidx.append(np.full(len(g), j, np.int32))
    if not pts:
        return np.empty((0, 3)), np.empty(0, np.int32)
    return np.concatenate(pts), np.concatenate(pidx)


def plane_active(rec, fid):
    """Dynamic planes are GT only inside their [frame_start, frame_end) window."""
    if not rec.get("dynamic"):
        return True
    fs = rec.get("frame_start")
    fe = rec.get("frame_end")
    if fs is None:
        return True
    return fid >= fs and (fe is None or fid < fe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/all/MonoGlass3D/monoglass_output")
    ap.add_argument("--pred-suffix", default="pred_glass",
                    help="NNNNNN_<suffix>.ply (pred_glass=MonoGlass3D, glassrecon_glass=GlassRecon)")
    ap.add_argument("--pred-world-frame", action="store_true", default=False,
                    help="Prediction PLYs are already in WORLD frame (per-frame global tracker export); "
                         "skip viewer_to_world.")
    ap.add_argument("--pred-dir", default=None,
                    help="Flat dir with prediction PLYs (default: inside each frame dir)")
    ap.add_argument("--ground-band", type=float, default=0.25,
                    help="Voxel centers below ground_z + this are 'ground' (m).")
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="Evaluate every Nth frame (use for dense realTestSaver captures).")
    ap.add_argument("--expel-win", type=int, default=0,
                    help="Spill self-correction window (inference frames): wrong voxels the method "
                         "stops predicting within this window are NOT counted as spill. 0 = off "
                         "(every wrong voxel counts). Use 5 for methods with spill-removal logic.")
    ap.add_argument("--scene-voxel", type=float, default=0.0,
                    help="Voxel-downsample each cloud on load (m). Keeps RAM sane on dense captures; "
                         "0.05 recommended for realTestSaver data. 0 = off.")
    args = ap.parse_args()

    root = Path(args.root)
    gts_dir = root / "gts"
    gt = json.loads((gts_dir / "gt_planes.json").read_text())["planes"]
    print(f"{len(gt)} GT planes")

    frames = discover_frames(root)[::max(1, args.frame_stride)]
    bad_fp = gts_dir / "bad_frames.json"
    if bad_fp.exists():
        bad = set(json.loads(bad_fp.read_text()).get("bad_frames", []))
        frames = [f for f in frames if f["fid"] not in bad]
        print(f"Skipping {len(bad)} bad-aligned frames")
    print(f"{len(frames)} frames (stride {args.frame_stride})")
    pred_dir = Path(args.pred_dir) if args.pred_dir else None

    # ── load all clouds + predictions once (world frame) ──
    clouds_w, preds_w, robots = [], [], []
    for f in frames:
        pc = np.asarray(o3d.io.read_point_cloud(str(f["cloud"])).points)
        if args.scene_voxel > 0 and len(pc):
            key = np.floor(pc / args.scene_voxel).astype(np.int64)
            _, ui = np.unique(key, axis=0, return_index=True)
            pc = pc[ui]
        clouds_w.append(viewer_to_world(pc, *f["pose"]).astype(np.float32))
        robots.append(viewer_to_world(np.zeros((1, 3)), *f["pose"])[0])
        base = pred_dir if pred_dir else f["cloud"].parent
        pf = base / f"{f['fid']:06d}_{args.pred_suffix}.ply"
        if pf.exists():
            pp = np.asarray(o3d.io.read_point_cloud(str(pf)).points)
            if args.pred_world_frame:
                preds_w.append(pp.astype(np.float64) if len(pp) else np.empty((0, 3)))
            else:
                preds_w.append(viewer_to_world(pp, *f["pose"]) if len(pp) else np.empty((0, 3)))
        else:
            preds_w.append(np.empty((0, 3)))
    all_scene = np.concatenate(clouds_w)
    ground_z = np.percentile(all_scene[:, 2], 5)
    print(f"scene pts={len(all_scene):,}  ground_z={ground_z:.2f}m")

    gt_pts, gt_pidx = sample_gt_quads(gt)
    dyn_planes = [j for j, rec in enumerate(gt) if rec.get("dynamic")]
    if dyn_planes:
        for j in dyn_planes:
            print(f"  dynamic GT plane #{j}: active frames "
                  f"[{gt[j].get('frame_start')}, {gt[j].get('frame_end')})")

    # ── fine grid for the light trace (occlusion is physical, not eval-grid) ──
    FINE = 0.2
    fine_glass = np.sort(np.unique(keys_of(gt_pts, FINE)))
    fine_centers = centers_of(fine_glass, FINE)
    fine_obst = np.sort(np.unique(keys_of(all_scene, FINE)))
    fine_block = fine_obst[~member(fine_glass, fine_obst)]
    # floor does not block line of sight
    fb_z = centers_of(fine_block, FINE)[:, 2]
    fine_block = np.sort(fine_block[fb_z >= ground_z + args.ground_band])
    print(f"fine trace grid {FINE}m: glass={len(fine_glass)} blockers={len(fine_block)}")

    # CUMULATIVE-BY-APPROACH thresholds: column T = "by the time the robot was T meters
    # away, was this voxel already detected?" -> detected in ANY frame with robot distance
    # in [T, 10]. A far (8-10m) detection therefore counts for every closer column too.
    BANDS = [10.0, 8.0, 5.0, 2.0, 1.0, 0.3]  # thresholds T (max range = max(DISTANCES))

    # per-resolution structures + fine->coarse glass mapping
    per_res = {}
    for res in RESOLUTIONS:
        glass_sorted = np.sort(np.unique(keys_of(gt_pts, res)))
        n_g = len(glass_sorted)
        # voxels of a STATIC plane are always GT; each dynamic plane's voxels switch
        # on/off with its frame window (a static-overlapped voxel stays always-GT).
        static_mask = np.zeros(n_g, bool)
        static_pt = ~np.isin(gt_pidx, dyn_planes)
        if static_pt.any():
            static_mask[np.searchsorted(glass_sorted, np.unique(keys_of(gt_pts[static_pt], res)))] = True
        dyn_vox_idx = {j: np.searchsorted(glass_sorted,
                                          np.unique(keys_of(gt_pts[gt_pidx == j], res)))
                       for j in dyn_planes}
        # fine->coarse glass index; a fine voxel whose CENTER rounds to a coarse cell not in
        # glass_sorted (grid-edge effect) is marked invalid and dropped from the vis mapping.
        _mf_key = keys_of(fine_centers, res)
        _mf_idx = np.searchsorted(glass_sorted, _mf_key)
        _mf_clamp = np.minimum(_mf_idx, n_g - 1)
        _mf_valid = (_mf_idx < n_g) & (glass_sorted[_mf_clamp] == _mf_key)
        per_res[res] = {
            "glass_sorted": glass_sorted,
            "static_mask": static_mask,
            "dyn_vox_idx": dyn_vox_idx,
            "glass_centers": centers_of(glass_sorted, res),
            "obst_sorted": np.sort(np.unique(keys_of(all_scene, res))),
            "map_fine": np.where(_mf_valid, _mf_clamp, 0),
            "map_fine_valid": _mf_valid,
            # per-GT-voxel lifetime records
            "eligible": {b: np.zeros(n_g, bool) for b in BANDS},  # visible from that band >=1 frame
            "detected": {b: np.zeros(n_g, bool) for b in BANDS},  # covered while visible in that band
            "ever": np.zeros(n_g, bool),                          # covered in ANY frame (no gating)
            # spill bookkeeping: {voxel_key: [first_seen, last_seen]} in INFERENCE-frame index.
            # A wrong voxel EXPELLED by the algorithm within EXPEL_WIN inference frames
            # (last-first < EXPEL_WIN) is self-corrected and NOT counted as spill.
            "spill_air": {}, "spill_ground": {}, "neutral": {},
        }
        print(f"[res {res}m] glass_voxels={n_g}  "
              f"obstacle_voxels={len(per_res[res]['obst_sorted'])}")

    step = FINE * 0.8
    s = 0.6 + np.arange(int((max(DISTANCES) - 0.6) / step) + 1) * step  # (S,)

    EXPEL_WIN = int(args.expel_win)  # 0 = off: last-first >= 0 always true -> all wrong voxels count
    fids = [f["fid"] for f in frames]
    inf_idx = -1    # counts only frames where this method produced a prediction
    for fi, (fid, T, pred) in enumerate(zip(fids, robots, preds_w)):
        if len(pred):
            inf_idx += 1
        # fine-grid light trace from the robot to every fine glass voxel
        fd = np.linalg.norm(fine_centers - T, axis=1)
        ci = np.where((fd > 0.3) & (fd <= max(DISTANCES)))[0]
        vis_fine = np.zeros(len(fine_glass), bool)
        if len(ci):
            dirs = (fine_centers[ci] - T) / fd[ci, None]
            valid = s[None, :] < (fd[ci] - 0.75 * FINE)[:, None]
            P = T[None, None, :] + dirs[:, None, :] * s[None, :, None]
            k = keys_of(P.reshape(-1, 3), FINE).reshape(len(ci), -1)
            blocked = member(fine_block, k.reshape(-1)).reshape(len(ci), -1) & valid
            vis_fine[ci] = ~blocked.any(axis=1)
        vis_fine[fd <= 0.6] = fd[fd <= 0.6] > 0.3  # too close to march: count as visible

        for res in RESOLUTIONS:
            R = per_res[res]
            glass_sorted = R["glass_sorted"]
            # coarse glass voxel visible if ANY of its fine children is visible
            vis = np.zeros(len(glass_sorted), bool)
            _mfv = R["map_fine_valid"]
            np.maximum.at(vis, R["map_fine"][_mfv], vis_fine[_mfv])
            d = np.linalg.norm(R["glass_centers"] - T, axis=1)

            pred_keys = np.empty(0, np.int64)
            if len(pred):
                pd = np.linalg.norm(pred - T, axis=1)
                pred_keys = np.unique(keys_of(pred[pd <= max(DISTANCES)], res))
            cov_glass = member(np.sort(pred_keys), glass_sorted) if len(pred_keys) else \
                np.zeros(len(glass_sorted), bool)

            # per-frame GT activity: static always on, dynamic only inside its window
            active = R["static_mask"]
            if R["dyn_vox_idx"]:
                active = active.copy()
                for j, vidx in R["dyn_vox_idx"].items():
                    if plane_active(gt[j], fid):
                        active[vidx] = True

            # per-GT-voxel record: cumulative "known by the time robot was T away" + ever
            for b in BANDS:
                in_band = vis & (d >= b) & (d <= max(DISTANCES)) & active
                R["eligible"][b] |= in_band
                R["detected"][b] |= in_band & cov_glass
            R["ever"] |= cov_glass & active

            # spill classification of predicted voxels (first/last inference-frame tracking)
            if len(pred_keys):
                # a hit on an INACTIVE dynamic plane is NOT glass -> falls through to spill
                if len(glass_sorted):
                    ii = np.minimum(np.searchsorted(glass_sorted, pred_keys), len(glass_sorted) - 1)
                    is_glass = (glass_sorted[ii] == pred_keys) & active[ii]
                else:
                    is_glass = np.zeros(len(pred_keys), bool)
                is_obst = member(R["obst_sorted"], pred_keys)
                pc_z = centers_of(pred_keys, res)[:, 2]
                is_ground = pc_z < ground_z + args.ground_band
                k_inf = inf_idx  # this method's inference-frame counter

                def _mark(dd, keys):
                    for kk in keys:
                        kk = int(kk)
                        e = dd.get(kk)
                        if e is None:
                            dd[kk] = [k_inf, k_inf]
                        else:
                            e[1] = k_inf
                _mark(R["spill_ground"], pred_keys[~is_glass & is_ground])
                _mark(R["spill_air"], pred_keys[~is_glass & ~is_obst & ~is_ground])
                _mark(R["neutral"], pred_keys[~is_glass & is_obst & ~is_ground])

    # ── spill placement accuracy: distance of each spill voxel to the nearest GT glass ──
    try:
        from scipy.spatial import cKDTree
        gt_kd = cKDTree(gt_pts)
    except Exception:
        gt_kd = None

    def spill_dists(key_set, res):
        if not key_set:
            return np.empty(0, np.float64)
        C = centers_of(np.array(sorted(key_set), np.int64), res)
        if gt_kd is not None:
            dd, _ = gt_kd.query(C, k=1)
            return dd
        return np.array([np.min(np.linalg.norm(gt_pts - c, axis=1)) for c in C])

    def dist_stats(dd):
        if len(dd) == 0:
            return {"n": 0}
        return {"n": int(len(dd)),
                "median_m": float(np.median(dd)), "mean_m": float(np.mean(dd)),
                "p90_m": float(np.percentile(dd, 90)),
                "frac_le_0.5m": float((dd <= 0.5).mean()),
                "frac_0.5_1m": float(((dd > 0.5) & (dd <= 1.0)).mean()),
                "frac_1_2m": float(((dd > 1.0) & (dd <= 2.0)).mean()),
                "frac_gt_2m": float((dd > 2.0).mean())}

    def persistent(dd):
        """Spill voxels NOT expelled: survived >= EXPEL_WIN inference frames."""
        return {k for k, (f0, f1) in dd.items() if (f1 - f0) >= EXPEL_WIN}

    results = {}
    for res in RESOLUTIONS:
        R = per_res[res]
        n_g = len(R["glass_sorted"])
        n_air_seen, n_gnd_seen = len(R["spill_air"]), len(R["spill_ground"])
        R["spill_air"] = persistent(R["spill_air"])
        R["spill_ground"] = persistent(R["spill_ground"])
        R["neutral"] = persistent(R["neutral"])
        air_d = spill_dists(R["spill_air"], res)
        gnd_d = spill_dists(R["spill_ground"], res)
        results[res] = {
            "glass_voxels": n_g,
            "band_coverage": {f"by_{b:g}m": {
                "eligible_voxels": int(R["eligible"][b].sum()),
                "detected_voxels": int(R["detected"][b].sum()),
                "coverage": (float(R["detected"][b].sum()) / float(R["eligible"][b].sum())
                             if R["eligible"][b].any() else float("nan")),
            } for b in BANDS},
            "ever_detected_voxels": int(R["ever"].sum()),
            "ever_detected_frac": float(R["ever"].sum()) / max(1, n_g),
            "spill_air_voxels": len(R["spill_air"]),
            "spill_air_expelled": n_air_seen - len(R["spill_air"]),
            "spill_ground_voxels": len(R["spill_ground"]),
            "spill_ground_expelled": n_gnd_seen - len(R["spill_ground"]),
            "neutral_obstacle_voxels": len(R["neutral"]),
            "spill_air_m3": len(R["spill_air"]) * res ** 3,
            "spill_ground_m3": len(R["spill_ground"]) * res ** 3,
            "spill_air_dist_to_gt": dist_stats(air_d),
            "spill_ground_dist_to_gt": dist_stats(gnd_d),
        }

    # ── tables ──
    name = args.pred_suffix
    print("\n" + "=" * 86)
    print(f"PER-GT-VOXEL GLASS DETECTION — prediction: {name}")
    print("(column 'by Tm' = voxel already detected at ANY distance >= T when robot reached T;")
    print(" far detections count for all closer columns. EVER = any frame, no gating.)")
    print("=" * 86)
    hdr = "res \\ col   " + "".join(f"{f'by {b:g}m':>10}" for b in BANDS) + f"{'EVER':>10}"
    print(hdr)
    for res in RESOLUTIONS:
        R = per_res[res]
        row = f"{res:>6.1f} m   "
        for b in BANDS:
            el = int(R["eligible"][b].sum())
            c = results[res]["band_coverage"][f"by_{b:g}m"]["coverage"]
            row += f"{c * 100:>9.1f}%" if el else f"{'n/a':>10}"
        row += f"{results[res]['ever_detected_frac'] * 100:>9.1f}%"
        print(row)
    print("\n(eligible GT voxels per band:)")
    for res in RESOLUTIONS:
        R = per_res[res]
        row = f"{res:>6.1f} m   "
        for b in BANDS:
            row += f"{int(R['eligible'][b].sum()):>10}"
        row += f"{results[res]['glass_voxels']:>10}"
        print(row)

    print(f"\nSPILL — PERSISTENT only (wrong voxels expelled by the method within {EXPEL_WIN} "
          f"inference frames are NOT counted) + distance to nearest GT glass")
    print(f"{'res':>6} {'air vox':>8} {'expelled':>9} {'m^3':>7} {'med':>6} {'p90':>6} {'<=0.5m':>7} {'>2m':>6} "
          f"| {'gnd vox':>8} {'m^3':>7} {'med':>6} | {'on-obst':>8}")
    for res in RESOLUTIONS:
        r = results[res]
        ad = r["spill_air_dist_to_gt"]; gd = r["spill_ground_dist_to_gt"]
        adm = f"{ad.get('median_m', 0):.2f}" if ad["n"] else "  -"
        adp = f"{ad.get('p90_m', 0):.2f}" if ad["n"] else "  -"
        adf = f"{ad.get('frac_le_0.5m', 0) * 100:.0f}%" if ad["n"] else "  -"
        adf2 = f"{ad.get('frac_gt_2m', 0) * 100:.0f}%" if ad["n"] else "  -"
        gdm = f"{gd.get('median_m', 0):.2f}" if gd["n"] else "  -"
        print(f"{res:>5.1f}m {r['spill_air_voxels']:>8} {r['spill_air_expelled']:>9} {r['spill_air_m3']:>7.2f} {adm:>6} {adp:>6} "
              f"{adf:>7} {adf2:>6} | {r['spill_ground_voxels']:>8} {r['spill_ground_m3']:>7.2f} {gdm:>6} "
              f"| {r['neutral_obstacle_voxels']:>8}")

    out = gts_dir / f"occupancy_eval_{name}.json"
    out.write_text(json.dumps(
        {"pred_suffix": name, "n_frames": len(frames), "n_gt_planes": len(gt),
         "ground_z": ground_z, "mode": "per_gt_voxel_bands",
         "results": {str(k): v for k, v in results.items()}}, indent=1, default=float))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
