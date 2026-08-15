#!/usr/bin/env python3
"""Run test_sam_efficiency.py across 5 configs and print a VRAM comparison table.

Configs:
  1. original SAM  (fp32)
  2. original SAM  bf16
  3. slim 2816     bf16
  4. original SAM  int8
  5. slim 2816     int8
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
SCRIPT = HERE / "test_sam_efficiency.py"

COMMON = [
    "--image-path", "rgb_000850.png",
    "--prompt", "glass",
    "--cached-text-features", "prompt_features/window_glass.pt",
    "--enable-segmentation",
    "--conf-th", "0.3",
]

SLIM_2816 = [
    "--student",
    "--ckpt-path", "checkpoints/slim_2816/student_final.pt",
    "--meta-json", "checkpoints/slim_2816/mlp_pruned_meta.json",
    "--mlp-hidden-dim", "2816",
]

CONFIGS = [
    ("original SAM  (fp32)", []),
    ("original SAM  bf16",   ["--bf16"]),
    ("slim 2816     bf16",   SLIM_2816 + ["--bf16"]),
    ("original SAM  int8",   ["--int8"]),
    ("slim 2816     int8",   SLIM_2816 + ["--int8"]),
]


def parse(out: str) -> dict:
    d = {"params_gb": None, "after_load_peak_res": None,
         "final_peak_alloc": None, "final_peak_res": None}

    m = re.search(r"total params:\s*([\d.]+)\s*GB", out)
    if m:
        d["params_gb"] = float(m.group(1))

    m = re.search(r"\[after model load\] CUDA memory:.*?peak_reserved=([\d.]+)\s*GB", out)
    if m:
        d["after_load_peak_res"] = float(m.group(1))

    m = re.search(r"\[final\] CUDA memory:.*?peak_allocated=([\d.]+)\s*GB.*?peak_reserved=([\d.]+)\s*GB", out)
    if m:
        d["final_peak_alloc"] = float(m.group(1))
        d["final_peak_res"] = float(m.group(2))

    return d


def main():
    rows = []
    for name, flags in CONFIGS:
        cmd = [PY, str(SCRIPT)] + COMMON + flags
        print(f"\n{'='*80}\nRunning: {name}\n  {' '.join(flags) or '(no extra flags)'}\n{'='*80}",
              flush=True)
        proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        d = parse(out)
        if d["final_peak_res"] is None:
            print("  !! failed to parse VRAM. Last 40 lines:")
            print("\n".join(out.splitlines()[-40:]))
        else:
            print(f"  params={d['params_gb']} GB  "
                  f"peak_alloc={d['final_peak_alloc']} GB  "
                  f"peak_reserved={d['final_peak_res']} GB")
        rows.append((name, d))

    # ── Markdown table ────────────────────────────────────────────────
    print("\n\n" + "=" * 80)
    print("VRAM COMPARISON TABLE")
    print("=" * 80 + "\n")

    def fmt(x):
        return f"{x:.3f}" if isinstance(x, float) else "n/a"

    print("| Config | Param mem (GB) | Peak alloc (GB) | Peak reserved (GB) |")
    print("|---|---:|---:|---:|")
    for name, d in rows:
        print(f"| {name.strip()} | {fmt(d['params_gb'])} | "
              f"{fmt(d['final_peak_alloc'])} | {fmt(d['final_peak_res'])} |")
    print()


if __name__ == "__main__":
    main()
