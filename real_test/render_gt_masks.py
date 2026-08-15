#!/usr/bin/env python3
"""Back-project annotated GT glass planes into every pinhole RGB frame to produce
per-frame binary GT masks, occlusion-aware ("trace of light"):

  1. GT quads (gts/gt_planes.json, world frame) -> camera frame via the frame pose.
  2. Per quad, analytic ray-quad intersection over the pixel grid (inside the quad's
     projected bbox) -> plane depth per pixel.
  3. OCCLUSION: the frame's lidar cloud is z-buffered into coarse pixel cells; a GT
     pixel is dropped when the scene holds a point clearly IN FRONT of the plane
     along that ray (occluder between robot and glass). See-through/behind lidar
     points do not occlude; cells with no lidar are treated as visible.

Outputs into <root>/gts/masks/:
  gtmask_%06d.png     binary GT glass mask (255 = visible GT glass)
  overlay_%06d.jpg    every Nth frame, mask tinted on the RGB (spot check)

Usage:
  conda run -n da2 python render_gt_masks.py --root .../gates_4th_floor_test [--overlay-every 50]
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import cv2
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parent))
from annotate_gt import discover_frames, quat_to_R, R_STATIC, T_STATIC


def world_to_cam(P, R_body, T):
    """world -> camera frame (x right, y down, z fwd). Inverse of the saver chain."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    sensor = (P - T) @ R_body
    vz = (sensor - T_STATIC) @ R_STATIC
    return np.stack([vz[:, 0], -vz[:, 2], vz[:, 1]], axis=1)  # viewer z-up -> camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--occ-cell-px", type=int, default=12,
                    help="Coarse cell size (px) for the lidar occlusion z-buffer.")
    ap.add_argument("--occ-margin-m", type=float, default=0.4,
                    help="Occluder must be at least this much NEARER than the plane to block it.")
    ap.add_argument("--overlay-every", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    args = ap.parse_args()

    root = Path(args.root)
    cam = json.loads((root / "camera_config.json").read_text())
    fx = cam["camera_internal"]["fx"]; fy = cam["camera_internal"]["fy"]
    cx = cam["camera_internal"]["cx"]; cy = cam["camera_internal"]["cy"]
    W = int(cam.get("width", 2 * cx)); H = int(cam.get("height", 2 * cy))
    yaw = np.radians(float(cam.get("pinhole_yaw_deg", 0.0)))
    pit = np.radians(float(cam.get("pinhole_pitch_deg", 0.0)))
    cyw, syw = np.cos(yaw), np.sin(yaw)
    cpt, spt = np.cos(pit), np.sin(pit)
    Rp = np.array([[cyw, syw * spt, syw * cpt],
                   [0.0, cpt, -spt],
                   [-syw, cyw * spt, cyw * cpt]])  # pinhole -> camera

    gt = json.loads((root / "gts" / "gt_planes.json").read_text())["planes"]
    quads_w = [np.asarray(p["corners_world"], np.float64) for p in gt]
    print(f"{len(quads_w)} GT planes, image {W}x{H}")

    frames = discover_frames(root)[::max(1, args.stride)]
    out_dir = root / "gts" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # pixel-ray grid in the PINHOLE frame (unit-z), reused every frame
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    cs = max(4, int(args.occ_cell_px))
    Wc, Hc = (W + cs - 1) // cs, (H + cs - 1) // cs

    t0 = time.time()
    for fi, f in enumerate(frames):
        R_body, T = f["pose"]

        # ── lidar depth z-buffer (coarse) for occlusion ──
        cl_v = np.asarray(o3d.io.read_point_cloud(str(f["cloud"])).points)
        cl_c = np.stack([cl_v[:, 0], -cl_v[:, 2], cl_v[:, 1]], axis=1)  # viewer -> camera
        cl_p = cl_c @ Rp                                                # camera -> pinhole frame
        z = cl_p[:, 2]
        ok = z > 0.05
        u = fx * cl_p[ok, 0] / z[ok] + cx
        v = fy * cl_p[ok, 1] / z[ok] + cy
        zi = z[ok]
        ui = (u / cs).astype(int); vi2 = (v / cs).astype(int)
        inb = (ui >= 0) & (ui < Wc) & (vi2 >= 0) & (vi2 < Hc)
        depth_c = np.full((Hc, Wc), np.inf, np.float32)
        np.minimum.at(depth_c, (vi2[inb], ui[inb]), zi[inb].astype(np.float32))

        # ── rasterize each GT quad with ray-plane intersection + occlusion ──
        mask = np.zeros((H, W), np.uint8)
        for rec, Q in zip(gt, quads_w):
            if rec.get("dynamic"):                          # dynamic plane: GT only in-window
                fs, fe = rec.get("frame_start"), rec.get("frame_end")
                if fs is not None and (f["fid"] < fs or (fe is not None and f["fid"] >= fe)):
                    continue
            qc = world_to_cam(Q, R_body, T) @ Rp            # 4 corners in the pinhole frame
            if (qc[:, 2] <= 0.1).all():
                continue                                    # fully behind the camera
            # projected bbox (clip corners at a near plane for the bbox estimate)
            zc = np.maximum(qc[:, 2], 0.1)
            pu = fx * qc[:, 0] / zc + cx
            pv = fy * qc[:, 1] / zc + cy
            if (qc[:, 2] <= 0.1).any():                    # partially behind: be generous
                u0, u1, v0, v1 = 0, W - 1, 0, H - 1
            else:
                u0 = int(np.clip(np.floor(pu.min()), 0, W - 1))
                u1 = int(np.clip(np.ceil(pu.max()), 0, W - 1))
                v0 = int(np.clip(np.floor(pv.min()), 0, H - 1))
                v1 = int(np.clip(np.ceil(pv.max()), 0, H - 1))
            if u1 <= u0 or v1 <= v0:
                continue
            TL, TR, BR, BL = qc
            eu = TR - TL                                    # quad axes (TL origin)
            ev = BL - TL
            n = np.cross(eu, ev)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            d0 = float(n @ TL)
            # rays for the sub-grid
            X = (uu[v0:v1 + 1, u0:u1 + 1] - cx) / fx
            Y = (vv[v0:v1 + 1, u0:u1 + 1] - cy) / fy
            den = n[0] * X + n[1] * Y + n[2]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = d0 / den                                # plane depth along each ray (z units)
            P3 = np.stack([X * t, Y * t, t], axis=-1)       # 3D intersection (pinhole frame)
            rel = P3 - TL
            a = (rel @ eu) / max(float(eu @ eu), 1e-12)
            b = (rel @ ev) / max(float(ev @ ev), 1e-12)
            inside = (t > 0.1) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1) & np.isfinite(t)
            if not inside.any():
                continue
            # trace-of-light: occluded where lidar sees something clearly nearer on this ray
            sub_v, sub_u = np.where(inside)
            gu = (sub_u + u0) // cs
            gv = (sub_v + v0) // cs
            scene_z = depth_c[gv, gu]
            visible = ~(scene_z < (t[inside] - args.occ_margin_m))
            mv = sub_v[visible] + v0
            mu = sub_u[visible] + u0
            mask[mv, mu] = 255

        cv2.imwrite(str(out_dir / f"gtmask_{f['fid']:06d}.png"), mask)
        if args.overlay_every > 0 and fi % args.overlay_every == 0:
            pin_fp = None
            for ext in (".jpg", ".png"):
                p = root / f"pinhole_{f['fid']:06d}{ext}"
                if p.exists():
                    pin_fp = p
                    break
            bgr = cv2.imread(str(pin_fp)) if pin_fp else None
            if bgr is not None and bgr.shape[:2] == (H, W):
                m = mask > 0
                bgr[m] = (0.4 * bgr[m] + 0.6 * np.array([0, 220, 80])).astype(np.uint8)
                cv2.imwrite(str(out_dir / f"overlay_{f['fid']:06d}.jpg"), bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        if fi % 200 == 0:
            el = time.time() - t0
            print(f"[{fi}/{len(frames)}] {el:.0f}s  ({el / max(1, fi + 1):.2f}s/frame)")

    print(f"\nDone: {len(frames)} masks -> {out_dir}/")


if __name__ == "__main__":
    main()
