# Glass Killer — tunables reference

Three layers of configuration, from most to least commonly touched:

1. **Launcher knobs** — the block at the top of `run_glass_killer_full.sh`. Edit these.
2. **Method configuration** — the `-p` lines the launcher passes. These are the tuned
   values of the method; change only when re-tuning.
3. **Node parameter defaults** — everything else. The defaults *are* the tuned values;
   override any of them by adding `-p name:=value` to the launcher.

---

## 1. Launcher knobs

| knob | default | meaning |
|---|---|---|
| `BAG` | — | ROS 2 bag (.mcap) to play. Set `PLAY_BAG=false` to use live sensors instead. |
| `BAG_LOOP` | false | Loop the bag forever. |
| `CONF_TH` | 0.3 | SAM3 detection confidence. Lower = more masks (more recall, more junk for the geometry gates to filter). 0.4 was the conservative old value. |
| `PRECISION` | bf16 | `bf16` (fast, default) / `int8` (lowest VRAM) / `fp32`. |
| `USE_FULL_SAM3` | false | `true` runs the ORIGINAL SAM3 (`sam3/sam3.pt`, ~3.3 GB) as the detector instead of the slim 2816 student — higher-quality masks, ~3x slower, more VRAM. |
| `USE_DA2` | false | DA2 depth-jump seed filtering (drops contact seeds that sit on a monocular depth discontinuity). Needs a Depth-Anything-V2 install at `DA2_DIR` with its metric checkpoints. Off in all reported evaluations. |
| `DA2_DIR` | /home/all/Depth-Anything-V2 | Depth-Anything-V2 repo root (exported to the node/pipeline as an env var). Only consulted when DA2 features are on. |
| `SAVE_OUTPUT` | true | Auto-save the global floor/plane map PNG periodically. |
| `SAVE_INPUT` | false | Dump raw cloud+rgb+pose per frame — replayable offline with `glass_killer_pipeline.py --habitat-dir`. |
| `MINIMAL_SAVE` | false | The `s`-key debug dump: minimal (true) or full (false). |
| `LAUNCH_STACK / _PROVIDER / _REPUBLISH / PLAY_BAG` | true | Which stages the launcher brings up; turn off any you start by hand. |
| `ROS_SETUP / STACK_DIR / CAM_INSTALL` | local paths | Your ROS 2 setup, autonomy-stack workspace, and camera provider workspace. **A new install must set these.** |

## 2. Method configuration (passed by the launcher)

| parameter | value | what it does |
|---|---|---|
| `par_check` | true | Master switch for the plane facing/parallelogram gate. |
| `par_360_angle` | true | ANGLE facing gate: candidate plane's facing vs the mask silhouette's trusted direction (360 great-circle / pinhole VP). Tolerance is length-adaptive: `0.75*arcsin(2*tau/L)`, tau=0.5 m, clamped to [5°, 30°] — long facades strict, small panes lenient. When the silhouette edge is too short to trust (<140 px), falls back to the classic side-length (dv/dh) test. |
| `h_edge_curve` | false | Horizontal bars are fit on ALL mask-edge columns (recovers silhouette rails). |
| `h_ray_hit_tol_px` | 0.0 | Corner-ray direction gate for horizontal bars: 0 = OFF. Direction validation is owned by the facing gate (measured: the corner-ray test rejects 1°-correct rails when mega-mask corners are noisy). |
| `min_cov` | 0.1 | Minimum seed-coverage fraction for a plane to place. |
| `grounding_cell_size` | 6 | Contact-seed grid cell (px); smaller = denser, tighter seeds. |
| `seed_grid_ring` / `seed_dilate` | true / 0 | Seeds = a tight 1-cell ring just outside the mask, no dilation. |
| `mask_clamp` | false | Do not trim placed planes to the 2D mask. |
| `reproject_evict` | true | The spill eviction system (see below). |
| `depth_sweep_evict` | false | Multi-hypothesis depth sweep OFF — spill eviction is the active depth corrector. |
| `obstacle_mode` | added | Publish `/added_obstacles` only (no `/registered_scan` injection). |
| `final_spill_dist_max_m` / `final_spill_thresh` | 2.0 / 0.4 | The looser OVERVIEW map only spill-evicts within 2 m and tolerates more spill. |
| `save_local_tug` / `save_reproject_panel` | true | Per-frame debug PNGs (seed-vs-floor tug; top-down + reprojection spill panel). |
| `empty_cache_every` | 1 | Torch CUDA cache trim every N frames (caps VRAM; 0 = keep warm, faster). |

## 3. Key node defaults (override with `-p name:=value`)

### Spill eviction (the tug-of-war + hard reject)

A tracked plane is re-projected into each new view; **spill** = the fraction of its visible
footprint that lands OUTSIDE the current glass mask.

| parameter | default | meaning |
|---|---|---|
| `spill_check_move_m` | 0.25 | Robot must move this far to trigger one spill check (motion-paced, not frame-paced). |
| `spill_cov_min` | 0.6 | A check only JUDGES when >=60% of the footprint is on the mask; below that the count freezes (occlusion/partial view is not evidence). |
| `spill_hard_frac` | 0.33 | **Hard reject**: any judged check with spill >= 33% evicts immediately — before baseline calibration, so a plane born misplaced cannot normalize its own badness. |
| `spill_base_n` | 3 | First N judged checks calibrate the plane's OWN baseline spill (its mask under-segmentation floor). |
| `spill_tug_start` | 0.10 | The tug counts only EXCESS spill above the plane's baseline; excess must exceed 10% before a rise counts. |
| `spill_persist` | 3 | Tug counter (rise vs previous check = +1, fall = −1, min 0); reaching 3 evicts. |
| `spill_dist_max_m` | 10.0 | No spill checks for planes farther than this. |
| `path_evict` / `floor_evict` | true | Also evict planes the robot drives through / trim planes into confirmed floor. |
| `place_dist_max_m` | 10.0 | Never place a plane farther than this from the robot. |

### Detection / model

| parameter | default | meaning |
|---|---|---|
| `prompt` | [glass, window] | SAM3 text prompts (must exist in the cached prompt features). |
| `student` / `ckpt_path` / `meta_json` | slim 2816 | Set by `USE_FULL_SAM3` in the launcher. |
| `cached_text_features` | window_glass.pt | Cached text-encoder output; regenerate with `sam3/save_prompt_features.py` (needs the full SAM3). |
| `device` | cuda | Inference device. |

### Map / publishing

| parameter | default | meaning |
|---|---|---|
| `enable_final_map` | true | Second, looser overview plane map (`/glass_killer/final_global_planes`). |
| `global_plane_height_m` / `global_plane_grid_m` | 2.0 / 0.05 | Published plane slab height and sampling. |
| `floor_check` | true | Global floor accumulation + green-floor trim of planes. |
| `plane_height_shrink` | 0.05 | Shrink each plane's top/bottom by 5% (avoids overhang past the glass). |
| `max_cloud_points` | 500000 | Per-frame LiDAR cap. |

### Pinhole node (`glass_killer_pinhole_node.py`)

| parameter | default | meaning |
|---|---|---|
| `image_topic` | /habitat/rgb | The RGB input topic. |
| `input_is_pano` | false | false: the topic already carries a PINHOLE image of ANY dimension (used directly). true: the topic is a 360 equirectangular pano; the node remaps it to a `pin_w` x `pin_h` view first. |
| `fx` / `fy` / `cx` / `cy` | 0 (auto) | Intrinsics of the direct pinhole input. 0 = auto: principal point at the image center, focal from `hfov_deg`. |
| `hfov_deg` | 100.8 | Horizontal FOV used to derive the focal when `fx` is 0 (100.8 deg = the evaluated native 1260x1008/f520 view). |
| `pin_w` / `pin_h` | 1260 / 1008 | Pano-mode output view size. |

### Doorway gate (off by default)

`doorway_gate=false` — the seed-vs-floor tug handles open doorways; the explicit
doorway prompt/lock machinery is disabled.

## 2026-09 additions (benchmark-frozen configuration)

**Angle gate (single-view orientation verification)**
- `--pinhole-dir-trust-min-span-px` — arming test: the gate only arms when the support quad's
  edge families span enough pixels to make the interpretation-plane directions well-conditioned
  (the 360 threshold is rescaled angularly from this value). Unarmed frames fall back to dv/dh.
- `--dir-trust-min-cond` — conditioning floor for the direction solve.
- `--clench-fallback-side-frac` — side tolerance for the dv/dh fallback when the gate is unarmed.
- `--pinhole-edge-border-inlier-frac`, `--pinhole-vp-truncate`, `--pinhole-quad-support(-pct)` —
  pinhole support-quad refinements (border-inlier filtering, vanishing-point truncation).

**Solving / placement**
- `--clench-small-fallback`, `--small-fallback-min-area-px`, `--small-fallback-topk` — small-pane
  fallback solver; `--clench-h-height-from-mask` — pillar height from mask evidence.
- `--extend-full-mask`, `--extend-mask-gap-px` — widen solved quads over mask parts dropped by
  largest-component cleaning.
- `--track-place-dist-max`, `--track-tug-max` — placement range cap and tug-eviction budget.

**Launcher (run_glass_killer_full.sh)**
- `RANGE_M=<m>` — one knob for sensing range: provider crop (`maxRange` launch arg), placement /
  spill radii, plane-fit ceiling, node projection crop.
- `PIPELINE=true` — 2-process split: background MAPPING node (owns the tracker) + foreground
  PERCEPTION node (`pipeline_split/gk_node.py`, roles via `-p role:=mapping|perception`).
- `RECORD_RUN=true` — canonical-run recording (trajectory + scene cloud + plane ledger),
  env-overridable.
