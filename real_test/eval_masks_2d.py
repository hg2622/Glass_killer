#!/usr/bin/env python3
"""2D segmentation eval vs the occlusion-aware GT masks (gts/masks/gtmask_*.png).

Compares, per frame and aggregated:
  - MonoGlass3D  : <root>/preds_mg3d/NNNNNN_pred_mask.png
  - SAM3 (glass_killer) : <gk-out>/frame_NNNNNN/sam3_glassmask_frameNNNNNN.png
(GlassRecon reuses the MonoGlass3D mask, so its 2D numbers are identical to MG3D.)

Metrics: IoU, precision, recall (GT-positive frames only for IoU/recall; plus
false-positive area on GT-empty frames).

Usage:
  conda run -n da2 python eval_masks_2d.py --root .../gates_4th_floor_test \
      --gk-out /home/all/Glass_killer/gate4_gk_out
"""
from pathlib import Path
import argparse
import json

import numpy as np
import cv2


def load_mask(fp, shape):
    if fp is None or not fp.exists():
        return None
    m = cv2.imread(str(fp), 0)
    if m is None:
        return None
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gk-out", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    gk = Path(args.gk_out)
    gt_dir = root / "gts" / "masks"
    bad_fp = root / "gts" / "bad_frames.json"
    bad = set(json.loads(bad_fp.read_text()).get("bad_frames", [])) if bad_fp.exists() else set()

    methods = {
        "monoglass3d": lambda i: root / "preds_mg3d" / f"{i}_pred_mask.png",
        "sam3_gk": lambda i: gk / f"frame_{i}" / f"sam3_glassmask_frame{i}.png",
    }
    agg = {m: {"I": 0, "U": 0, "TP": 0, "FP": 0, "FN": 0, "n": 0, "fp_empty": 0, "n_empty": 0}
           for m in methods}

    gt_files = sorted(gt_dir.glob("gtmask_*.png"))
    n_eval = 0
    for gfp in gt_files:
        idx = gfp.stem.split("_")[1]
        if int(idx) in bad:
            continue
        # only frames where at least one method produced output (stride alignment)
        preds = {m: fn(idx) for m, fn in methods.items()}
        if not any(p.exists() for p in preds.values()):
            continue
        gt = cv2.imread(str(gfp), 0) > 127
        n_eval += 1
        for m, pfp in preds.items():
            pm = load_mask(pfp, gt.shape)
            if pm is None:
                continue
            inter = int((gt & pm).sum()); union = int((gt | pm).sum())
            a = agg[m]
            a["I"] += inter; a["U"] += union
            a["TP"] += inter
            a["FP"] += int((~gt & pm).sum())
            a["FN"] += int((gt & ~pm).sum())
            a["n"] += 1
            if not gt.any():
                a["fp_empty"] += int(pm.sum()); a["n_empty"] += 1

    print(f"\n2D MASK EVAL vs occlusion-aware GT — {n_eval} frames")
    print(f"{'method':<14} {'IoU':>7} {'precision':>10} {'recall':>8} {'frames':>7}")
    out = {}
    for m, a in agg.items():
        if a["n"] == 0:
            continue
        iou = a["I"] / max(1, a["U"])
        prec = a["TP"] / max(1, a["TP"] + a["FP"])
        rec = a["TP"] / max(1, a["TP"] + a["FN"])
        print(f"{m:<14} {iou * 100:>6.1f}% {prec * 100:>9.1f}% {rec * 100:>7.1f}% {a['n']:>7}")
        out[m] = {"iou": iou, "precision": prec, "recall": rec, "frames": a["n"]}
    (root / "gts" / "mask_eval_2d.json").write_text(json.dumps(out, indent=1))
    print(f"Saved -> {root / 'gts' / 'mask_eval_2d.json'}")


if __name__ == "__main__":
    main()
