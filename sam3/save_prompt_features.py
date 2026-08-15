#!/usr/bin/env python3
"""
Encode text prompts with the FULL SAM3 model (text encoder present) and save
the resulting feature dict to a .pt file for later use by the slim/student
model that has no text encoder.

Saved file format
-----------------
A plain torch.save dict:
{
    "prompts": ["window", "glass", ...],   # list of prompt strings (in order)
    "language_features": Tensor,           # (seq_len, N, 256)
    "language_mask":     Tensor,           # (N, seq_len)
    "language_embeds":   Tensor,           # (seq_len, N, 256) – before transformer encoder
}

Usage example
-------------
conda run -n sam3 python3 save_prompt_features.py \
    --ckpt-path /home/all/Downloads/sam3.pt \
    --prompts window glass \
    --output-path /home/all/Glass_killer/sam3/prompt_features/window_glass.pt \
    --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sam3 import build_sam3_image_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Save SAM3 text-prompt features")
    p.add_argument(
        "--ckpt-path",
        required=True,
        help="Path to the FULL SAM3 checkpoint (must contain text encoder weights).",
    )
    p.add_argument(
        "--prompts",
        nargs="+",
        required=True,
        help="One or more text prompts to encode, e.g. --prompts window glass.",
    )
    p.add_argument(
        "--output-path",
        required=True,
        help="Where to save the feature file, e.g. prompt_features/window_glass.pt",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run encoding on (default: cuda if available).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_path = Path(args.output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device
    prompts = list(args.prompts)

    print(f"Loading FULL SAM3 model from: {args.ckpt_path}")
    model = build_sam3_image_model(
        checkpoint_path=args.ckpt_path,
        load_from_HF=False,
        eval_mode=True,
        enable_segmentation=False,   # only need text encoder
        enable_inst_interactivity=False,
        device=device,
        compile=False,
    )
    model.eval()

    # Verify the text encoder is present
    if model.backbone.language_backbone is None:
        raise RuntimeError(
            "The loaded checkpoint has no text encoder (language_backbone is None). "
            "Use the FULL SAM3 checkpoint, not the slim/student one."
        )

    print(f"Encoding {len(prompts)} prompt(s): {prompts}")
    with torch.inference_mode():
        text_outputs = model.backbone.forward_text(prompts, device=device)

    # Move to CPU for storage-efficient, device-agnostic saving
    saved: dict = {"prompts": prompts}
    for key, val in text_outputs.items():
        if isinstance(val, torch.Tensor):
            saved[key] = val.cpu()
            print(f"  {key}: shape={tuple(val.shape)}, dtype={val.dtype}")
        else:
            saved[key] = val

    torch.save(saved, str(out_path))
    print(f"\nSaved prompt features -> {out_path}")
    print("Load with: cached = torch.load('<path>', map_location='cpu')")
    print("Keys:", list(saved.keys()))


if __name__ == "__main__":
    main()



# conda run -n sam3 python3 save_prompt_features.py \
#     --ckpt-path /home/all/Glass_killer/sam3/sam3.pt \
#     --prompts window glass \
#     --output-path prompt_features/window_glass.pt \
#     --device cuda