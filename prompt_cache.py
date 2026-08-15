"""Cached SAM3 text-prompt features (offline text encoder) + shared mask color table."""
import argparse
from typing import Dict, List, Tuple

import torch


_PROMPT_AXIS = {
    "language_features": 1,   # (seq, prompt, 256)
    "language_embeds":   1,   # (seq, prompt, 1024)
    "language_mask":     0,   # (prompt, seq)
    "text_features":     0,   # (prompt, ...)
}


MASK_COLORS_BGR: List[Tuple[int, int, int]] = [
    (  0, 220, 255),
    (255,  80,   0),
    (  0, 255,  80),
    (255,   0, 220),
    (  0, 140, 255),
    (220, 255,   0),
    (255,   0, 100),
    (  0, 255, 220),
    (255, 180,   0),
    (100,   0, 255),
    (180, 255,   0),
    (  0, 100, 255),
]


def load_per_prompt_feats(args: argparse.Namespace, device: torch.device) -> List[Dict]:
    cached         = torch.load(args.cached_text_features, map_location="cpu", weights_only=False)
    cached_prompts = [p.lower() for p in cached.get("prompts", [])]
    n_prompts      = len(cached_prompts)
    per_prompt_feats: List[Dict] = []
    for prompt in args.prompt:
        pl  = prompt.lower()
        idx = cached_prompts.index(pl) if pl in cached_prompts else 0
        tf: Dict = {}
        for key, val in cached.items():
            if key == "prompts" or not isinstance(val, torch.Tensor):
                continue
            axis = _PROMPT_AXIS.get(key, None)
            if axis is not None and val.ndim > axis and val.shape[axis] == n_prompts:
                sl = [slice(None)] * val.ndim
                sl[axis] = slice(idx, idx + 1)
                tf[key] = val[tuple(sl)].to(device)
            else:
                tf[key] = val.to(device)
        per_prompt_feats.append(tf)
    return per_prompt_feats
