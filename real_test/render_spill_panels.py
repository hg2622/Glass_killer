#!/usr/bin/env python3
"""Render per-frame REPROJ-SPILL debug panels from a --track-spill-log run.

For each frame: pano RGB + SAM union mask (blue tint + contours) + every tracked
plane's quad reprojected (colored by verdict) + a text block per plane with ALL
the numbers the eviction threshold sees:
    spill  = frac of visible plane samples OFF the mask   (legacy test, thr 0.20/0.45)
    iou    = footprint-vs-mask IoU                        (det gate, >= 0.5)
    lam    = depth-sweep evidence (max voter)             (evict >= bound)
    uL/uR  vs m0/m1 = predicted vs matched silhouette edges (px)

Usage:
  python render_spill_panels.py --log /tmp/sz_bigplane/spill_log.jsonl \
      --frames-dir /tmp/sz_sub --out-frames /tmp/sz_bigplane/out \
      --save .../debug_bigplane_180_310
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

RS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float64)
TS = np.array([-0.12, -0.075, 0.255])


def quat_R(qx, qy, qz, qw):
    n = (qx*qx+qy*qy+qz*qz+qw*qw) ** .5
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([[1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
                     [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
                     [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])


def world_to_pano(P, pose, W, H):
    Rb, T = pose
    Pv = ((P - T) @ Rb - TS) @ RS
    cam = np.stack([Pv[:, 0], -Pv[:, 2], Pv[:, 1]], 1)
    hori = np.sqrt(cam[:, 0]**2 + cam[:, 2]**2)
    u = W/(2*np.pi)*np.arctan2(cam[:, 0], cam[:, 2]) + W/2 + 1
    v = W/(2*np.pi)*np.arctan(cam[:, 1]/(hori+1e-9)) + H/2 + 1
    return u, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--frames-dir", required=True, help="dir with rgb_/pose_ (the run's habitat dir)")
    ap.add_argument("--out-frames", required=True, help="the run's out dir (frame_*/sam3_glassmask_*)")
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    fdir = Path(args.frames_dir)
    fids = sorted(int(p.stem.split("_")[1]) for p in fdir.glob("cloud_*.ply"))
    recs = [json.loads(l) for l in open(args.log)]
    by_t = defaultdict(list)
    for r in recs:
        by_t[r["t"]].append(r)
    out = Path(args.save)
    out.mkdir(parents=True, exist_ok=True)

    for t, fid in enumerate(fids):
        if t not in by_t:
            continue
        rgb_p = next(iter(fdir.glob(f"rgb_{fid:06d}.*")), None)
        if rgb_p is None:
            continue
        img = cv2.imread(str(rgb_p))
        H, W = img.shape[:2]
        v = [float(x) for x in (fdir / f"pose_{fid:06d}.txt").read_text().split()]
        pose = (quat_R(*v[3:7]), np.array(v[:3]))
        mask_p = Path(args.out_frames) / f"frame_{fid:06d}" / f"sam3_glassmask_frame{fid:06d}.png"
        if mask_p.exists():
            m = cv2.imread(str(mask_p), 0) > 127
            img[m] = (0.65 * img[m] + 0.35 * np.array([255, 160, 40])).astype(np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (255, 200, 60), 1)

        y_txt = 22
        for r in sorted(by_t[t], key=lambda r: -np.linalg.norm(
                np.asarray(r["p1"][:2]) - np.asarray(r["p0"][:2]))):
            p0 = np.asarray(r["p0"], np.float64); p1 = np.asarray(r["p1"], np.float64)
            v0 = r["v0"] if r["v0"] is not None else 0.0
            v1 = r["v1"] if r["v1"] is not None else 2.0
            Q = np.array([[p0[0], p0[1], v0], [p1[0], p1[1], v0],
                          [p1[0], p1[1], v1], [p0[0], p0[1], v1]])
            uu, vv = world_to_pano(Q, pose, W, H)
            if uu.max() - uu.min() > W / 2:      # seam wrap: skip drawing (still in text)
                col = (128, 128, 128)
            sw = r.get("sweep") or {}
            col = (0, 0, 255) if r["evicted"] else \
                  ((0, 255, 255) if r["det"] else (180, 180, 180))
            pts = np.stack([uu % W, np.clip(vv, 0, H-1)], 1).astype(np.int32)
            cv2.polylines(img, [pts], True, col, 2)
            cv2.putText(img, f"#{r['pid']}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, .55, col, 2)
            L = float(np.linalg.norm(p1[:2] - p0[:2]))
            line = (f"#{r['pid']:>3} L={L:4.1f}m D={r['cur_dist']:4.1f} spill={r['spill']:.2f} "
                    f"iou={r['iou']:.2f} det={int(r['det'])}")
            if sw:
                line += (f" | lam={sw.get('lam')} win={sw.get('winner')} "
                         f"uL/uR={sw.get('uL')}/{sw.get('uR')} m0/m1={sw.get('m0')}/{sw.get('m1')}")
            else:
                line += " | sweep: NO CHECK (gate)"
            cv2.putText(img, line, (8, y_txt), cv2.FONT_HERSHEY_SIMPLEX, .42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            y_txt += 16
        cv2.putText(img, f"fid {fid:06d}  (yellow=detected  gray=no-det  red=evicted)",
                    (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (200, 255, 200), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"panel_{fid:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"saved panels -> {out}")


if __name__ == "__main__":
    main()
