#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib

# Force non-interactive backend so no GUI windows are opened.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import sam3
from sam3 import build_sam3_image_model
from sam3.model.data_misc import FindStage, interpolate
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results
from torch.amp import autocast


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prompted SAM3 for glass/window-like objects on one image or a folder."
    )
    parser.add_argument("--image-path", type=str, default=None, help="Path to a single image.")
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Folder to process recursively. If set, this is used instead of --image-path.",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Input RGB folder path (alias of --image-dir). Outputs are written to <path>/sam_mask.",
    )
    parser.add_argument(
        "--input-rgb-path",
        type=str,
        default=None,
        help="Simple alias for input RGB folder path.",
    )
    parser.add_argument("--ckpt-path", type=str, default="sam3.pt", help="Path to SAM3 checkpoint.")
    parser.add_argument("--conf-th", type=float, default=0.5, help="Detection confidence threshold.")
    parser.add_argument(
        "--max-dets-per-prompt",
        type=int,
        default=8,
        help="Max kept detections per prompt per image (<=0 keeps all).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="sam3_glass_output",
        help="Directory to save output visualizations.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=[
            "glass",
            "window",
            # "glass door",
            # "glass wall",
            # "glass panel",
            # "window pane",
            # "sliding glass door",
            # "windshield",
            # "transparent partition",
            
        ],
        help="Text prompts for SAM3 grounding.",
    )
    parser.add_argument(
        "--cover-th",
        type=float,
        default=0.9,
        help="Drop a smaller mask if this fraction of it is covered by a larger mask.",
    )
    parser.add_argument(
        "--expand-px",
        type=int,
        default=8,
        help="Expand each saved binary mask by this many pixels (morphological dilation).",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="rgb_*.png",
        help="Filename glob to filter images when using --image-dir/--path (default: rgb_*.png).",
    )
    parser.add_argument(
        "--sample-num",
        type=int,
        default=0,
        help="Randomly sample this many images from the input folder (<=0 means use all).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed used when --sample-num > 0.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of images per GPU batch (reduce to 1 if OOM).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip frames whose mask subfolder already contains at least one mask PNG.",
    )
    parser.add_argument(
        "--bbox-only",
        action="store_true",
        help="Run detection only (boxes + scores), skip mask decoding/saving.",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save visualization images to --output-dir. Disabled by default for headless mask-only runs.",
    )
    parser.add_argument(
        "--save-attn-proxy",
        action="store_true",
        help="Save attribution-style attention proxy maps from mask probabilities.",
    )
    parser.add_argument(
        "--attn-alpha",
        type=float,
        default=0.55,
        help="Alpha for attention proxy heatmap overlay.",
    )
    return parser.parse_args()


def collect_image_paths(image_path: str | None, image_dir: str | None, glob_pattern: str = "") -> list[Path]:
    if image_dir:
        root = Path(image_dir)
        if not root.exists():
            raise FileNotFoundError(f"Image folder not found: {root}")
        if glob_pattern:
            # glob_pattern uses root.rglob so it searches recursively and excludes sam_mask
            paths = sorted(
                p for p in root.rglob(glob_pattern)
                if p.is_file() and "sam_mask" not in p.parts
            )
        else:
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            paths = sorted(
                p for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in exts and "sam_mask" not in p.parts
            )
        if not paths:
            raise RuntimeError(f"No matching images found in folder: {root} (glob={glob_pattern!r})")
        return paths

    if image_path is None:
        raise ValueError("Provide either --image-dir or --image-path.")

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    return [p]


def merge_unique_masks_strict(dets_img: list[dict]) -> list[dict]:
    """Keep unique masks and remove masks completely inside larger ones.

    If mask A is fully inside mask B, A is dropped. Identical masks are also deduplicated.
    """
    if len(dets_img) <= 1:
        return dets_img

    def _area(d: dict) -> int:
        return int(d["mask"].sum().item())

    # Process large masks first so enclosed masks are dropped later.
    ordered = sorted(dets_img, key=lambda d: (_area(d), float(d.get("score", 0.0))), reverse=True)
    kept: list[dict] = []

    for cand in ordered:
        mask_c = cand["mask"]
        area_c = int(mask_c.sum().item())
        if area_c <= 0:
            continue

        drop_cand = False
        for existing in kept:
            mask_e = existing["mask"]
            area_e = int(mask_e.sum().item())
            inter = int(torch.logical_and(mask_c, mask_e).sum().item())

            # Candidate fully contained in an existing larger/equal mask.
            if inter == area_c and area_e >= area_c:
                drop_cand = True
                break

        if not drop_cand:
            kept.append(cand)

    return kept


def _expand_mask(mask: torch.Tensor, expand_px: int) -> torch.Tensor:
    if int(expand_px) <= 0:
        return mask
    k = int(expand_px) * 2 + 1
    x = mask.to(torch.float32).unsqueeze(0).unsqueeze(0)
    y = torch.nn.functional.max_pool2d(x, kernel_size=k, stride=1, padding=int(expand_px))
    return (y[0, 0] > 0.5)


def _save_masks_for_image(mask_dir: Path, dets_img: list[dict], expand_px: int = 8) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(dets_img):
        mask_expanded = _expand_mask(d["mask"], int(expand_px))
        mask = mask_expanded.to(torch.uint8).cpu().numpy() * 255
        score = float(d.get("score", 0.0))
        prompt = str(d.get("prompt", "mask")).replace(" ", "_")
        mask_name = f"mask_{i:03d}_{prompt}_{score:.3f}.png"
        Image.fromarray(mask, mode="L").save(mask_dir / mask_name)


def _save_bboxes_for_image(bbox_dir: Path, dets_img: list[dict]) -> None:
    bbox_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, d in enumerate(dets_img):
        box = d["box"]
        rows.append(
            {
                "id": int(i),
                "prompt": str(d.get("prompt", "")),
                "score": float(d.get("score", 0.0)),
                "box": [float(v) for v in box.tolist()],
            }
        )
    (bbox_dir / "detections.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _save_attention_proxy_for_image(
    out_path: Path,
    image_pil: Image.Image,
    dets_img: list[dict],
    alpha: float = 0.55,
) -> None:
    """Save an attribution-style focus map from weighted mask probabilities.

    Note: this is not raw transformer attention weights.
    """
    prob_maps = []
    weights = []
    for d in dets_img:
        mp = d.get("mask_prob", None)
        if mp is None:
            continue
        prob_maps.append(mp.to(torch.float32))
        weights.append(float(d.get("score", 0.0)))

    if not prob_maps:
        return

    stacked = torch.stack(prob_maps, dim=0)  # [N,H,W]
    w = torch.tensor(weights, dtype=torch.float32)
    if float(w.sum().item()) <= 0:
        w = torch.ones_like(w)
    w = w / w.sum()

    attn = (stacked * w[:, None, None]).sum(dim=0)
    attn = attn - attn.min()
    attn = attn / attn.max().clamp_min(1e-6)
    attn_np = attn.cpu().numpy()

    rgb_np = np.asarray(image_pil.convert("RGB"), dtype=np.float32) / 255.0

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    axs[0].imshow(rgb_np)
    axs[0].set_title("RGB")
    axs[0].axis("off")

    axs[1].imshow(rgb_np)
    axs[1].imshow(attn_np, cmap="jet", alpha=float(alpha), vmin=0.0, vmax=1.0)
    axs[1].set_title("SAM3 Attention Proxy")
    axs[1].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def run_multi_prompt_grounding_for_image_idx(
    model,
    backbone_out_all,
    img_idx: int,
    H: int,
    W: int,
    prompts: list[str],
    conf_th: float,
    max_dets_per_prompt: int,
    bbox_only: bool,
):
    num_prompts = len(prompts)
    print(f"Running grounding for image {img_idx} ({H}x{W}) with {num_prompts} prompts")

    img_ids = torch.full((num_prompts,), img_idx, dtype=torch.long, device=device)
    text_ids = torch.arange(num_prompts, dtype=torch.long, device=device)

    find_input = FindStage(
        img_ids=img_ids,
        text_ids=text_ids,
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    geometric_prompt = model._get_dummy_prompt(num_prompts=num_prompts)

    t0 = time.time()
    if device.type == "cuda":
        with autocast("cuda", dtype=torch.bfloat16):
            outputs = model.forward_grounding(
                backbone_out=backbone_out_all,
                find_input=find_input,
                find_target=None,
                geometric_prompt=geometric_prompt,
            )
    else:
        outputs = model.forward_grounding(
            backbone_out=backbone_out_all,
            find_input=find_input,
            find_target=None,
            geometric_prompt=geometric_prompt,
        )
    print(f"  forward_grounding: {time.time() - t0:.3f} s")

    pred_boxes = outputs["pred_boxes"]
    pred_logits = outputs["pred_logits"]
    pred_masks = outputs["pred_masks"]
    presence_logit = outputs.get("presence_logit_dec", None)

    probs = pred_logits.sigmoid().squeeze(-1)
    if presence_logit is not None:
        probs = probs * presence_logit.sigmoid()

    P, Q = probs.shape
    _, _, h_small, w_small = pred_masks.shape

    all_detections = []
    for p in range(P):
        keep = probs[p] > conf_th
        if not keep.any():
            continue

        kept_indices = torch.nonzero(keep, as_tuple=False).flatten()
        if max_dets_per_prompt > 0 and kept_indices.numel() > max_dets_per_prompt:
            kept_scores = probs[p, kept_indices]
            topk = torch.topk(kept_scores, k=max_dets_per_prompt, largest=True).indices
            kept_indices = kept_indices[topk]

        for q in kept_indices:
            mask_up = None
            mask_prob = None
            if not bbox_only:
                mask_small = pred_masks[p, q].view(1, 1, h_small, w_small)
                mask_prob = interpolate(
                    mask_small,
                    (H, W),
                    mode="bilinear",
                    align_corners=False,
                ).sigmoid()[0, 0]
                mask_up = mask_prob > 0.5

            all_detections.append(
                {
                    "image_idx": int(img_idx),
                    "prompt": prompts[p],
                    "score": float(probs[p, q].item()),
                    "box": pred_boxes[p, q].detach().cpu(),
                    "mask_prob": None if mask_prob is None else mask_prob.detach().cpu(),
                    "mask": None if mask_up is None else mask_up.detach().cpu(),
                }
            )

    del outputs, pred_boxes, pred_logits, pred_masks, probs, presence_logit
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Image {img_idx}: detections={len(all_detections)}")
    return all_detections


def suppress_covered_small_masks(dets_img: list[dict], cover_th: float = 0.9) -> list[dict]:
    """
    Remove a small mask if it is mostly covered by any larger mask.

    Coverage is defined as:
        coverage = intersection(small, large) / area(small)
    If coverage >= cover_th, the small mask is dropped.
    """
    if len(dets_img) <= 1:
        return dets_img
    if dets_img[0].get("mask", None) is None:
        return dets_img

    areas = [int(d["mask"].sum().item()) for d in dets_img]
    keep = [True] * len(dets_img)

    for i in range(len(dets_img)):
        if not keep[i]:
            continue
        area_i = areas[i]
        if area_i <= 0:
            keep[i] = False
            continue

        mask_i = dets_img[i]["mask"]
        for j in range(len(dets_img)):
            if i == j or not keep[i]:
                continue

            area_j = areas[j]
            if area_j <= area_i:
                continue

            inter = torch.logical_and(mask_i, dets_img[j]["mask"]).sum().item()
            cover_ratio = inter / float(area_i)
            if cover_ratio >= cover_th:
                keep[i] = False

    filtered = [d for d, k in zip(dets_img, keep) if k]
    return filtered


def main():
    args = parse_args()
    image_dir = args.input_rgb_path if args.input_rgb_path else (args.path if args.path else args.image_dir)

    # For the simplified folder workflow, default to all common image files.
    glob_pattern = args.glob
    if (args.input_rgb_path or args.path) and args.glob == "rgb_*.png":
        glob_pattern = ""

    image_paths = collect_image_paths(args.image_path, image_dir, glob_pattern=glob_pattern)

    if args.sample_num > 0 and args.sample_num < len(image_paths):
        rnd = random.Random(int(args.sample_seed))
        image_paths = sorted(rnd.sample(image_paths, int(args.sample_num)), key=lambda p: p.name)
        print(f"Using random sample: {len(image_paths)} images (seed={args.sample_seed})")
    elif args.sample_num > 0:
        print(f"Requested sample-num={args.sample_num} >= available images; using all {len(image_paths)} images")

    output_dir = Path(args.output_dir)
    if args.save_vis:
        output_dir.mkdir(parents=True, exist_ok=True)

    if image_dir is not None:
        sam_mask_root = Path(image_dir) / "sam_mask"
    elif args.image_path is not None:
        sam_mask_root = Path(args.image_path).resolve().parent / "sam_mask"
    else:
        raise ValueError("Provide either --path/--image-dir or --image-path.")
    sam_mask_root.mkdir(parents=True, exist_ok=True)

    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = os.path.join(sam3_root, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")

    print("Device:", device)
    print("Prompts:", args.prompts)
    print(f"Loaded {len(image_paths)} image(s)")

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=str(device),
        eval_mode=True,
        checkpoint_path=args.ckpt_path,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    model.eval().to(device)

    processor = Sam3Processor(model, confidence_threshold=args.conf_th)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Encode text prompts once — stays on GPU, only ~few hundred MB
    t_text0 = time.time()
    with torch.inference_mode():
        if device.type == "cuda":
            with autocast("cuda", dtype=torch.bfloat16):
                text_outputs_all = model.backbone.forward_text(args.prompts, device=str(device))
        else:
            text_outputs_all = model.backbone.forward_text(args.prompts, device=str(device))
    print(f"Text encoder time: {time.time() - t_text0:.3f} s")

    batch_size = max(1, int(args.batch_size))
    t_total = time.time()
    n_total = len(image_paths)

    for batch_start in range(0, n_total, batch_size):
        batch_paths = image_paths[batch_start: batch_start + batch_size]

        # --skip-existing: skip images that are fully evaluated.
        # Rules:
        #   - sentinel <name>.evaluated exists  → evaluated, no detections found → skip
        #   - bbox_only mode: bbox dir with detections.json exists → skip
        #   - normal mode: both mask dir (with masks) AND bbox dir (with detections.json) exist → skip
        #   - mask exists but bbox missing (or vice versa) → incomplete, re-evaluate
        if args.skip_existing:
            filtered = []
            for p in batch_paths:
                mask_subdir = sam_mask_root / f"{p.name}_mask"
                bbox_subdir = sam_mask_root / f"{p.name}_bbox"
                sentinel = sam_mask_root / f"{p.name}.evaluated"
                has_masks = mask_subdir.exists() and any(mask_subdir.glob("mask_*.png"))
                has_bboxes = bbox_subdir.exists() and (bbox_subdir / "detections.json").exists()
                if sentinel.exists():
                    print(f"[SKIP] {p.name} (evaluated — no detections)")
                elif args.bbox_only and has_bboxes:
                    print(f"[SKIP] {p.name} (bboxes already exist)")
                elif not args.bbox_only and has_masks and has_bboxes:
                    print(f"[SKIP] {p.name} (masks and bboxes already exist)")
                elif not args.bbox_only and has_masks and not has_bboxes:
                    print(f"[REEVAL] {p.name} (masks exist but bboxes missing — re-evaluating)")
                    filtered.append(p)
                elif not args.bbox_only and has_bboxes and not has_masks:
                    print(f"[REEVAL] {p.name} (bboxes exist but masks missing — re-evaluating)")
                    filtered.append(p)
                else:
                    filtered.append(p)
            batch_paths = filtered
        if not batch_paths:
            continue

        print(f"\n[BATCH] {batch_start+1}–{min(batch_start+len(batch_paths), n_total)}/{n_total}")
        images = [Image.open(p).convert("RGB") for p in batch_paths]

        t_backbone0 = time.time()
        state_batch = processor.set_image_batch(images)
        print(f"  backbone: {time.time() - t_backbone0:.3f} s")

        backbone_out_all = dict(state_batch["backbone_out"])
        backbone_out_all.update(text_outputs_all)
        heights = state_batch["original_heights"]
        widths = state_batch["original_widths"]

        for local_idx, img_path in enumerate(batch_paths):
            dets_img = run_multi_prompt_grounding_for_image_idx(
                model=model,
                backbone_out_all=backbone_out_all,
                img_idx=local_idx,
                H=heights[local_idx],
                W=widths[local_idx],
                prompts=args.prompts,
                conf_th=args.conf_th,
                max_dets_per_prompt=args.max_dets_per_prompt,
                bbox_only=args.bbox_only,
            )

            if not dets_img:
                print(f"  {img_path.name}: no detections, skipping save.")
                # Write a sentinel so --skip-existing can recognise this image was evaluated.
                (sam_mask_root / f"{img_path.name}.evaluated").touch()
                continue

            if args.bbox_only:
                bbox_subdir = sam_mask_root / f"{img_path.name}_bbox"
                _save_bboxes_for_image(bbox_subdir, dets_img)
                print(f"  {img_path.name}: saved {len(dets_img)} bbox detections → {bbox_subdir}")
                continue

            before = len(dets_img)
            dets_img = suppress_covered_small_masks(dets_img, cover_th=args.cover_th)
            dets_img = merge_unique_masks_strict(dets_img)
            after = len(dets_img)
            if after < before:
                print(f"  {img_path.name}: removed {before - after} covered masks ({before}→{after})")

            mask_subdir = sam_mask_root / f"{img_path.name}_mask"
            _save_masks_for_image(mask_subdir, dets_img, expand_px=int(args.expand_px))
            print(f"  {img_path.name}: saved {len(dets_img)} masks → {mask_subdir}")

            if args.save_vis:
                aggregated_state = {
                    "masks": torch.stack([d["mask"] for d in dets_img], dim=0),
                    "boxes": torch.stack([d["box"] for d in dets_img], dim=0),
                    "scores": torch.tensor([d["score"] for d in dets_img]),
                    "labels": [d["prompt"] for d in dets_img],
                }
                save_path = output_dir / img_path.name
                plot_results(images[local_idx], aggregated_state)
                plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
                plt.close("all")
                print(f"  {img_path.name}: saved vis → {save_path}")

            if args.save_attn_proxy:
                attn_path = output_dir / f"{img_path.stem}_attn_proxy.png"
                _save_attention_proxy_for_image(
                    out_path=attn_path,
                    image_pil=images[local_idx],
                    dets_img=dets_img,
                    alpha=args.attn_alpha,
                )
                print(f"  {img_path.name}: saved attention proxy → {attn_path}")

        # Free backbone features before next batch
        del backbone_out_all, state_batch, images
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nTotal time: {time.time() - t_total:.1f} s  ({n_total} images)")
    if device.type == "cuda":
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
        print(f"Peak CUDA allocated: {peak_alloc_gb:.3f} GiB")
        print(f"Peak CUDA reserved : {peak_reserved_gb:.3f} GiB")
    else:
        print("CUDA not active; VRAM stats unavailable (running on CPU).")


if __name__ == "__main__":
    main()



# python sam3_glass_mask.py \
#   --path /home/all/Glass_killer/facade_glass \
#   --ckpt-path sam3.pt \
#   --glob "*.jpg" \
#   --output-dir /home/all/Glass_killer/facade_glass/sam3_mask


# python /home/all/Glass_killer/sam3/sam3_glass_mask.py \
#   --input-rgb-path /home/all/Desktop/Glass_dataset/campus_walk1/frames \
#   --sample-num 10 \
#   --output-dir /home/all/Glass_killer/sam3/debug_attn \
#   --save-attn-proxy