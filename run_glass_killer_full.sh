#!/bin/bash
# One-shot launcher for the FULL Glass Killer bag pipeline. The Glass Killer NODE starts FIRST (loads
# its models in the foreground); everything else (stack, provider, republish, bag) is brought up in
# parallel right after, so they load while the node loads.
#   node (foreground) + [stack -> provider -> republish -> bag play] in parallel
# Ctrl-C tears the whole group down (SIGINT trap + kill 0).
# ============================ KNOBS (edit these) ============================
USE_ALIGN=false       # DA2 pinhole<->lidar alignment          (node: use_pinhole_align)
USE_DA2=false    # DA2 depth-jump seed filtering           (node: use_da2)
PAR_CHECK=true   # the ANGLE gate (tau/length-adaptive facing check; falls back to dv/dh when
                   # the silhouette can't vouch). false = NO par gate at all (slanted planes admitted)
H_EDGE_CURVE=false  # horizontal-bar: false = use ALL edge columns (recovers silhouette bars; true=restrict span)
H_RAY_HIT_TOL=0.0   # 0 = direction gate OFF (curve-repair + facing check own direction validation)
SAVE_INPUT=false       # dump raw cloud+rgb per frame (replayable)(node: save_input)
SAVE_OUTPUT=true       # auto-save the global floor/plane map PNG (node: save_auto_map)
MINIMAL_SAVE=false     # SPACE dump: true=minimal, false=full     (node: keysave_full = !MINIMAL_SAVE)
PRECISION=bf16        # bf16 | int8 | fp32                       (node: precision)
OBSTACLE_MODE=added    # scan | added | both (added=/added_obstacles only, NO /registered_scan injection)
CONF_TH=0.3           # SAM3 detection confidence               (node: conf_th)
COV_TH=0.1           # min seed-coverage frac to place a plane  (node: min_cov; 0.0=pick top-cov, 0.20=old)
EMPTY_CACHE_EVERY=1  # torch empty_cache every N frames to cap VRAM (0=keep-warm/fast; 1=~1GB, slower)
MASK_CLAMP=false      # trim every placed plane to the 2D glass mask (all RViz plane topics show it)
DOORWAY_GATE=false    # OFF: no "open doorway" decode/lock/skip (the seed-vs-floor green-trim handles doorways)
FLOOR_CHECK=true      # global-map floor check: OFF = no floor accumulation / green cells / green-trim
TERRAIN_FLOOR=false    # floor evidence from the autonomy stack's /terrain_map (intensity<=0.1m = ground)
                      # instead of the SAM3 floor decode -> saves ~0.19s/frame; false = SAM3 floor
GROUNDING_CELL=6      # seed grid cell size (px): finer = more/tighter contact seeds (10=old, 6=finer)
SEED_GRID_RING=true   # seeds = ring of grid cells JUST OUTSIDE the mask (no pixel dilate/cut)
SEED_RING_CELLS=1     # ring THICKNESS in grid cells (1 = tight clinging ring on the mask edge)
SEED_DILATE=0         # global-map seed spread rings (0 = single grid cell, no dilation)
SEED_FLOOR_VTOL=0.05  # a seed within this height (m) above a floor point keeps that cell SEED (0.05 = only seeds essentially ON the floor are shielded)
FLOOR_SEED_CLEAR=0.2  # floor within this (m, top-down) of a SEED is discarded -> seeds get FIRST CLAIM where they land
FLOOR_REJECT=0.20     # candidate rejected when >= this frac of its (unsupported) width touches floor
SAVE_LOCAL_TUG=true   # per-frame PNG of seed-vs-floor tug in a local window around the robot
REPROJECT_EVICT=true   # SPILL-RISE eviction (coverage gate + high-water increase counter)
DEPTH_SWEEP_EVICT=false # multi-hypothesis depth sweep (OFF: spill-rise is the active depth evictor)
PATH_EVICT=false       # robot-path-through-plane eviction
FLOOR_EVICT=true       # green-floor eviction/trim
SPILL_COV_MIN=0.5      # judge only when >= this frac of footprint on mask (coverage); below it the tug count STAYS
SPILL_TUG_START=0.10   # EXCESS over the plane's own floor must exceed this before a RISE counts +1
SPILL_BASE_N=2         # well-observed checks to calibrate each plane's own under-segmentation spill floor
SPILL_HARD=0.30       # judged spill >= this frac -> DIRECT evict (no baseline calibrate / no tug)
SPILL_PERSIST=2        # spill-TUG net count (rise=+1, fall=-1, min 0) to evict
SPILL_CHECK_MOVE=0.1  # robot movement (m) that paces ONE spill check
SPILL_THRESH=0.30      # (legacy hard-threshold: UNUSED by the rise rule; kept for arg compat)
SPILL_IOU_MIN=0.5      # (legacy IoU det gate: UNUSED by the rise rule; superseded by SPILL_COV_MIN)
SPILL_MAX=0.50         # (legacy immediate-evict: UNUSED by the rise rule)
PLANE_HEIGHT_SHRINK=0.05  # shrink each fitted plane's top+bottom inward by this frac (0.05 = 5% each end)
SPILL_PLANE_OCC=true   # spill test: a plane can be OCCLUDED by another plane in front of it (not just LiDAR)
CORNER_SEG_CURVE=true  # seed the corner curves from the occlusion-robust good edge segment (not raw silhouette corners)
SPILL_BASELINE=0.4     # (unused by the move-paced check; kept for reference)
SPILL_DIST_MAX=10.0     # no spill comparison for planes farther than this (m) from the robot
PLACE_DIST_MAX=10.0    # never place a plane farther than this (m) from the robot
FINAL_MAP=true         # publish a 2nd looser OVERVIEW map (/glass_killer/final_global_planes)
FINAL_SPILL_DIST=2.0   # overview map only spill-evicts within this radius (m); farther planes persist
FINAL_SPILL_THRESH=0.4 # overview map spill frac to count as a hit (higher = more tolerant than current)
SAVE_REPROJECT=true    # save per-frame panel: topdown(evicted red) | rgb+reprojection(spill)

# Which stages to launch (turn off any you start by hand)
LAUNCH_STACK=true
LAUNCH_PROVIDER=true
LAUNCH_REPUBLISH=true
PLAY_BAG=true
# /home/all/Desktop/Glass_killer_real_test/office1
# /home/all/Downloads/gates_5th_floor.mcap
BAG=${BAG:-/home/all/Desktop/Glass_killer_real_test/office1}   # or BAG=... ./run_glass_killer_full.sh
BAG_LOOP=false         # true -> --loop the bag
# ===========================================================================

ROS_SETUP=/opt/ros/jazzy/setup.bash
STACK_DIR=/home/all/autonomy_stack_mecanum_wheel_platform
CAM_INSTALL=/home/all/360_camera/install/setup.bash
KEYSAVE_FULL=true; [ "$MINIMAL_SAVE" = "true" ] && KEYSAVE_FULL=false

cleanup() { echo; echo "[launcher] Ctrl-C -> shutting everything down..."; kill 0 2>/dev/null
            pkill -f "system_bagfile.launch" 2>/dev/null
            pkill -f "glass_killer.launch"  2>/dev/null
            pkill -f "ros2 bag play"        2>/dev/null; }
trap cleanup SIGINT SIGTERM EXIT

# Bring up everything else in parallel, right after the node starts (no warmup wait).
deferred_start() {
  if [ "$LAUNCH_STACK" = "true" ]; then
    echo "[launcher] starting autonomy stack (system_bagfile.sh)..."
    ( cd "$STACK_DIR" && ./system_bagfile.sh ) &
    sleep 6
  fi
  if [ "$LAUNCH_PROVIDER" = "true" ]; then
    echo "[launcher] starting glass_killer provider..."
    ( source "$ROS_SETUP"; [ -f "$CAM_INSTALL" ] && source "$CAM_INSTALL"
      exec ros2 launch extrinsic_latency_calib glass_killer.launch ) &
    sleep 3
  fi
  if [ "$LAUNCH_REPUBLISH" = "true" ]; then
    echo "[launcher] starting image republish (compressed -> raw)..."
    ( source "$ROS_SETUP"
      exec ros2 run image_transport republish --ros-args \
        -p in_transport:=compressed -p out_transport:=raw \
        --remap in/compressed:=/camera/image/compressed --remap out:=/camera/image ) &
    sleep 1
  fi
  if [ "$PLAY_BAG" = "true" ]; then
    echo "[launcher] playing bag: $BAG"
    LOOP=""; [ "$BAG_LOOP" = "true" ] && LOOP="--loop"
    # --disable-keyboard-controls + stdin from /dev/null so bag play never grabs the terminal. The
    # NODE owns the keyboard and drives the bag via the rosbag2 player SERVICES (toggle_paused,
    # set_rate): in the node terminal -> s=save 5 frames, SPACE=pause/resume bag, UP/DOWN=faster/slower.
    ( source "$ROS_SETUP"; [ -f "$STACK_DIR/install/setup.bash" ] && source "$STACK_DIR/install/setup.bash"
      exec ros2 bag play --disable-keyboard-controls $LOOP "$BAG" < /dev/null ) &
  fi
}
deferred_start &

# The Glass Killer node -- FIRST and FOREGROUND (loads models now; keeps stdin for SPACE-key save).
echo "[launcher] starting Glass Killer node FIRST (loading models; the rest comes up in parallel)"
echo "[launcher] align=$USE_ALIGN da2=$USE_DA2 par_check=$PAR_CHECK save_input=$SAVE_INPUT" \
     "save_output=$SAVE_OUTPUT keysave_full=$KEYSAVE_FULL precision=$PRECISION obstacle_mode=$OBSTACLE_MODE"
source "$ROS_SETUP"; [ -f "$CAM_INSTALL" ] && source "$CAM_INSTALL"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # trim reserved pool / avoid fragmentation OOM
conda run -n sam3 --no-capture-output python "$(dirname "$0")/glass_killer_ros_node.py" --ros-args \
  -p use_pinhole_align:=$USE_ALIGN \
  -p use_da2:=$USE_DA2 \
  -p par_check:=$PAR_CHECK \
  -p par_360_angle:=$PAR_CHECK \
  -p h_edge_curve:=$H_EDGE_CURVE \
  -p h_ray_hit_tol_px:=$H_RAY_HIT_TOL \
  -p save_input:=$SAVE_INPUT \
  -p save_auto_map:=$SAVE_OUTPUT \
  -p keysave_full:=$KEYSAVE_FULL \
  -p precision:=$PRECISION \
  -p obstacle_mode:=$OBSTACLE_MODE \
  -p conf_th:=$CONF_TH \
  -p min_cov:=$COV_TH \
  -p empty_cache_every:=$EMPTY_CACHE_EVERY \
  -p mask_clamp:=$MASK_CLAMP \
  -p doorway_gate:=$DOORWAY_GATE \
  -p floor_check:=$FLOOR_CHECK \
  -p use_terrain_floor:=$TERRAIN_FLOOR \
  -p grounding_cell_size:=$GROUNDING_CELL \
  -p seed_grid_ring:=$SEED_GRID_RING \
  -p seed_ring_cells:=$SEED_RING_CELLS \
  -p seed_dilate:=$SEED_DILATE \
  -p seed_floor_vtol:=$SEED_FLOOR_VTOL \
  -p save_local_tug:=$SAVE_LOCAL_TUG \
  -p reproject_evict:=$REPROJECT_EVICT \
  -p depth_sweep_evict:=$DEPTH_SWEEP_EVICT \
  -p path_evict:=$PATH_EVICT \
  -p floor_evict:=$FLOOR_EVICT \
  -p spill_thresh:=$SPILL_THRESH \
  -p spill_iou_min:=$SPILL_IOU_MIN \
  -p spill_cov_min:=$SPILL_COV_MIN \
  -p spill_tug_start:=$SPILL_TUG_START \
  -p spill_base_n:=$SPILL_BASE_N \
  -p floor_seed_clear_m:=$FLOOR_SEED_CLEAR \
  -p floor_reject_frac:=$FLOOR_REJECT \
  -p spill_hard_frac:=$SPILL_HARD \
  -p spill_persist:=$SPILL_PERSIST \
  -p spill_baseline_min_m:=$SPILL_BASELINE \
  -p spill_check_move_m:=$SPILL_CHECK_MOVE \
  -p spill_max:=$SPILL_MAX \
  -p plane_height_shrink:=$PLANE_HEIGHT_SHRINK \
  -p spill_plane_occ:=$SPILL_PLANE_OCC \
  -p corner_seg_curve:=$CORNER_SEG_CURVE \
  -p spill_dist_max_m:=$SPILL_DIST_MAX \
  -p place_dist_max_m:=$PLACE_DIST_MAX \
  -p enable_final_map:=$FINAL_MAP \
  -p final_spill_dist_max_m:=$FINAL_SPILL_DIST \
  -p final_spill_thresh:=$FINAL_SPILL_THRESH \
  -p save_reproject_panel:=$SAVE_REPROJECT
