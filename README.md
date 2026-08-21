# Glass Killer

LiDAR + SAM3 glass detection and mapping for mobile robots. A slim SAM3 student segments
glass in 360 panoramas (or pinhole images); LiDAR "clench" geometry places metrically
accurate vertical glass planes; a world-frame tracker merges, verifies (spill tug-of-war +
hard-spill eviction) and publishes a persistent glass map for navigation.

## Layout

```
.                          # node + core pipeline (run from this directory)
├── run_glass_killer_full.sh        # one-shot launcher: node + stack + provider + bag (all knobs on top)
├── glass_killer_ros_node.py        # ROS 2 node (360 pano live; keyboard: SPACE pause, s save)
├── glass_killer_pinhole_node.py    # ROS 2 node (pinhole camera variant)
├── glass_killer_pipeline.py        # CORE pipeline: SAM3 masks -> silhouette/curve repair ->
│                                   #   LiDAR clench (pillars/horizontal bars) -> angle-par gate ->
│                                   #   world tracker (merge/spill-evict) ; also the offline batch runner
├── sam3_backbone.py                # SAM3/DA2 model builders + per-frame encode/decode helpers
├── pinhole_da2_align.py            # DA2 <-> lidar scale alignment for the live node
├── ply_io.py                       # minimal PLY read/write
├── prompt_cache.py                 # cached text-prompt features + mask color table
├── sam3/                           # customized SAM3 (code only -- see below)
└── real_test/                      # evaluation + ground-truth tooling
```

## sam3/ (customized SAM3, code only)

Upstream SAM3 package (`sam3/sam3/`, installable via `pyproject.toml`) plus the Glass Killer
extras:

* `load_slim_sam3.py` — builds the pruned depth-12 slim student from a checkpoint
* `save_prompt_features.py` — caches text-prompt features (e.g. "glass window") to a .pt
* `sam3_glass_mask.py` — standalone glass-mask utility
* `vram_table.py` — VRAM/latency benchmark of the slim variants

**Checkpoints are NOT included.** Place them as:

```
sam3/checkpoints/slim_2816/student_final.pt
sam3/checkpoints/slim_2816/mlp_pruned_meta.json
sam3/prompt_features/window_glass.pt     # or regenerate: python sam3/save_prompt_features.py
```

## Environment / dependencies

Everything Python runs in ONE conda env (ours is named `sam3`; the launcher and all
commands use `conda run -n sam3`). The configuration that makes SAM3 + DA2 + the ROS node
coexist:

| component | version (tested) | notes |
|---|---|---|
| Python | **3.12** | required — the codebase and ROS 2 Jazzy bindings target 3.12 |
| PyTorch | 2.10.0 + CUDA 13.0 | bf16 inference on any Ampere+ GPU; `torchvision` 0.25 |
| numpy | **1.26.x** | pinned < 2.0 (open3d / cv_bridge compatibility) |
| opencv-python | 4.13 | pano remap, mask ops, PNG/JPG I/O |
| timm, einops, huggingface_hub | 1.0.x / 0.8 / any | SAM3 + DA2 backbones |
| Pillow, scipy, matplotlib | any recent | image I/O, eval plots |
| open3d | 0.19 | only for `real_test/annotate_gt.py` (GT annotator GUI) |
| ROS 2 Jazzy (`rclpy`) | system install | the env inherits it by sourcing `setup.bash` BEFORE
  launching (the launcher does this) — no pip-installed ROS packages needed |

Setup from scratch:

```bash
conda create -n sam3 python=3.12
conda activate sam3
pip install torch torchvision            # pick the CUDA build matching your driver
pip install "numpy<2" opencv-python pillow timm einops huggingface_hub scipy matplotlib open3d
pip install -e sam3/                     # the vendored SAM3 package (pyproject.toml)
```

DA2 (optional, only for `USE_DA2` / pinhole alignment): clone Depth-Anything-V2 anywhere,
download its metric checkpoints, and set `DA2_DIR` to the repo root — it is imported from
that path, not pip-installed.

GPU sizing: the slim 2816 student in bf16 with `empty_cache_every=1` keeps steady VRAM in
the low single-digit GB and runs a full pano frame in well under a second on a laptop RTX
GPU; the full SAM3 (~3.3 GB checkpoint) needs roughly 3x the compute and memory.

## Data (sample rosbag)

A sample 360° rosbag (equirectangular panorama + Livox Mid-360 registered scans +
state estimation, ROS 2 mcap) is published on Hugging Face:
<https://huggingface.co/datasets/22guoh/glass-killer-bags>

```bash
pip install -U huggingface_hub
hf download 22guoh/glass-killer-bags --repo-type dataset --include "office1/*" --local-dir .
```

Play it through the full pipeline with the autonomy stack (the launcher plays the bag and
brings the stack up for you):

```bash
BAG=$(pwd)/office1 ./run_glass_killer_full.sh
```

## Running

### Live (robot / bag playback)

Edit the knobs at the top of `run_glass_killer_full.sh` (bag path, confidence, precision,
slim student vs full SAM3, external workspace paths) — see **TUNABLES.md** for every
parameter, including the tuned method configuration and the spill-eviction system — then:

```bash
./run_glass_killer_full.sh
```

External dependencies (paths set inside the script): ROS 2 (Jazzy), the autonomy stack
(SLAM/odometry + RViz), the 360-camera provider launch, `image_transport` republish.
Python env: conda `sam3` (PyTorch + CUDA), optional Depth-Anything-V2 for DA2 features.

### Offline batch (saved frames -> planes + eval exports)

```bash
python glass_killer_pipeline.py \
  --habitat-dir <frames_dir> --out-dir <out> \
  --cached-text-features sam3/prompt_features/window_glass.pt --prompt glass window \
  --student --ckpt-path sam3/checkpoints/slim_2816/student_final.pt \
  --meta-json sam3/checkpoints/slim_2816/mlp_pruned_meta.json --mlp-hidden-dim 2816 \
  --bf16 --no-da2 --conf-th 0.3 --no-occ-check --corner-curve-repair \
  --par-360-angle --pinhole-par-tau-m 0.5 --no-clench-h-edge-curve \
  --grounding-cell-size 6 --track-reproject-evict \
  --save-minimal --save-global-planes-per-frame          # world-frame per-frame tracker export
# pinhole: add  --pinhole-cfg <camera_config.json>
```

`<frames_dir>` is the flat "realTestSaver" layout: `cloud_NNNNNN.ply`, `rgb_NNNNNN.jpg`
(and/or `pinhole_NNNNNN.jpg`), `pose_NNNNNN.txt`, `camera_config.json`.

## real_test/ (evaluation)

* `annotate_gt.py` — click-to-annotate GT glass planes on the LiDAR map
  (`--start-plane <id>` jumps to a saved plane; D=dynamic, Z=undo pick, W=delete, R=restore)
* `eval_occupancy.py` — per-GT-voxel detection bands (by 10/8/5/2/1 m) + persistent spill.
  Use `--pred-world-frame` with the tracker exports and `--scene-voxel 0.1` to bound RAM.
* `make_topdown_compare.py` — multi-method top-down grid (GT / detected / missed /
  misplaced) with the robot path
* `eval_masks_2d.py`, `render_gt_masks.py`, `make_occupancy_grid_plys.py`,
  `render_spill_panels.py` — 2D mask eval + visual tooling

Per scene: predictions in a flat dir of `NNNNNN_glasskiller_glass.ply`, GT in
`<scene>/gts/gt_planes.json`.

## Notes

* DA2 features (`USE_DA2` in the launcher, `use_da2`/`use_pinhole_align` node params) need a
  Depth-Anything-V2 install; point the `DA2_DIR` env var (or launcher knob) at its repo root.
  Not needed for the default configuration (`--no-da2`).
* The slim-student distillation checkpoints were produced offline; only the loader is
  included here.
