#!/bin/bash
# One-shot launcher for the FULL Glass Killer pipeline. The Glass Killer NODE starts FIRST
# (loads its models in the foreground); everything else (stack, provider, republish, bag)
# is brought up in parallel while the models load. Ctrl-C tears the whole group down.
#
# In the node terminal:  SPACE = pause/resume bag   s = save 5 debug frames   UP/DOWN = bag rate
# ================================ KNOBS ====================================
BAG=${BAG:-/home/all/Desktop/Glass_killer_real_test/gates_5th_floor.mcap}   # ROS 2 bag (mcap); or BAG=... ./run_glass_killer_full.sh; PLAY_BAG=false for live sensors
BAG_LOOP=false        # true -> loop the bag forever
CONF_TH=0.3           # SAM3 glass-detection confidence threshold
PRECISION=bf16        # bf16 | int8 | fp32
USE_FULL_SAM3=false   # false = slim 2816 student (fast, default); true = ORIGINAL SAM3 as the
                      # detector (needs sam3/sam3.pt ~3.3GB; higher quality masks, ~3x slower)
USE_DA2=false         # DA2 depth-jump seed filtering (needs Depth-Anything-V2; set DA2_DIR below)
DA2_DIR=/home/all/Depth-Anything-V2   # Depth-Anything-V2 repo root (checkpoints/ inside); used only if USE_DA2
SAVE_OUTPUT=true      # auto-save the global floor/plane map PNG
SAVE_INPUT=false      # dump raw cloud+rgb per frame (replayable with glass_killer_pipeline.py)
MINIMAL_SAVE=false    # s-key dump: true = minimal, false = full debug
# Which stages to launch (turn off any you start by hand). If your system ALREADY publishes
# /registered_scan + /state_estimation + /camera/image, set LAUNCH_STACK=false PLAY_BAG=false --
# the provider + node in THIS repo are then all you need.
LAUNCH_STACK=true     # SLAM/odometry autonomy stack + RViz (external; supplies /registered_scan + /state_estimation)
LAUNCH_PROVIDER=true  # 5s-stack provider (VENDORED in ros_provider/; auto-built on first run)
LAUNCH_REPUBLISH=true # compressed -> raw image bridge (standard image_transport pkg)
PLAY_BAG=true
# External dependencies (only the ROS install and, if LAUNCH_STACK, the SLAM stack)
ROS_SETUP=/opt/ros/jazzy/setup.bash
STACK_DIR=/home/all/autonomy_stack_mecanum_wheel_platform
# ===========================================================================
# Below the node launch carries the TUNED METHOD CONFIGURATION (angle-par gate, clench
# geometry, spill-tug + hard-spill eviction). Parameters not listed use the node defaults,
# which ARE the tuned values -- edit only if you are re-tuning the method.

KEYSAVE_FULL=true; [ "$MINIMAL_SAVE" = "true" ] && KEYSAVE_FULL=false
GK_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$USE_FULL_SAM3" = "true" ]; then
  STUDENT=false
  CKPT=$GK_DIR/sam3/sam3.pt                                      # original SAM3 checkpoint
  META=""                                                        # no prune meta for the full model
else
  STUDENT=true
  CKPT=$GK_DIR/sam3/checkpoints/slim_2816/student_final.pt       # slim 2816 student
  META=$GK_DIR/sam3/checkpoints/slim_2816/mlp_pruned_meta.json
fi
FEATS=$GK_DIR/sam3/prompt_features/window_glass.pt               # cached text-prompt features
[ -f "$CKPT" ] || { echo "[launcher] MISSING checkpoint: $CKPT (see sam3/checkpoints/*/README.md)"; exit 1; }
[ -f "$FEATS" ] || { echo "[launcher] MISSING prompt features: $FEATS (see sam3/prompt_features/README.md)"; exit 1; }

cleanup() { echo; echo "[launcher] Ctrl-C -> shutting everything down..."; kill 0 2>/dev/null
            pkill -f "system_bagfile.launch" 2>/dev/null
            pkill -f "glass_killer.launch"  2>/dev/null
            pkill -f "ros2 bag play"        2>/dev/null; }
trap cleanup SIGINT SIGTERM EXIT

deferred_start() {
  if [ "$LAUNCH_STACK" = "true" ]; then
    echo "[launcher] starting autonomy stack (system_bagfile.sh)..."
    ( cd "$STACK_DIR" && ./system_bagfile.sh ) &
    sleep 6
  fi
  if [ "$LAUNCH_PROVIDER" = "true" ]; then
    PROV_SETUP=$GK_DIR/ros_provider/install/setup.bash
    if [ ! -f "$PROV_SETUP" ]; then
      echo "[launcher] building the vendored provider package (first run only)..."
      # build in a CLEAN environment: an active conda env breaks the build twice over
      # (its python lacks catkin_pkg; its libcurl breaks the GDAL/PCL link)
      env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" PATH=/usr/local/bin:/usr/bin:/bin \
        bash -c "source '$ROS_SETUP'; cd '$GK_DIR/ros_provider' && colcon build" || \
        { echo "[launcher] provider build FAILED (needs ros-jazzy pcl_ros/cv_bridge dev pkgs)"; exit 1; }
    fi
    echo "[launcher] starting glass_killer provider (5s scan stack + pano/pose republish)..."
    ( source "$ROS_SETUP"; source "$PROV_SETUP"
      exec ros2 launch glass_killer_provider glass_killer_provider.launch ) &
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
    # --disable-keyboard-controls + stdin from /dev/null so bag play never grabs the terminal;
    # the NODE owns the keyboard and drives the bag via the rosbag2 player services.
    ( source "$ROS_SETUP"; [ -f "$STACK_DIR/install/setup.bash" ] && source "$STACK_DIR/install/setup.bash"
      exec ros2 bag play --disable-keyboard-controls $LOOP "$BAG" < /dev/null ) &
  fi
}
deferred_start &

echo "[launcher] starting Glass Killer node FIRST (loading models; the rest comes up in parallel)"
source "$ROS_SETUP"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # avoid fragmentation OOM
export DA2_DIR
conda run -n sam3 --no-capture-output python "$(dirname "$0")/glass_killer_ros_node.py" --ros-args \
  -p conf_th:=$CONF_TH \
  -p precision:=$PRECISION \
  -p use_da2:=$USE_DA2 \
  -p student:=$STUDENT \
  -p ckpt_path:=$CKPT \
  -p meta_json:="$META" \
  -p cached_text_features:=$FEATS \
  -p save_auto_map:=$SAVE_OUTPUT \
  -p save_input:=$SAVE_INPUT \
  -p keysave_full:=$KEYSAVE_FULL \
  -p par_check:=true \
  -p par_360_angle:=true \
  -p h_edge_curve:=false \
  -p h_ray_hit_tol_px:=0.0 \
  -p min_cov:=0.1 \
  -p grounding_cell_size:=6 \
  -p seed_grid_ring:=true \
  -p seed_dilate:=0 \
  -p mask_clamp:=false \
  -p reproject_evict:=true \
  -p depth_sweep_evict:=false \
  -p obstacle_mode:=added \
  -p final_spill_dist_max_m:=2.0 \
  -p final_spill_thresh:=0.4 \
  -p save_local_tug:=true \
  -p save_reproject_panel:=true \
  -p empty_cache_every:=1
# Method parameters above, in one line each:
#   par_check + par_360_angle  : tau/length-adaptive ANGLE facing gate (great-circle d3)
#   h_edge_curve=false         : horizontal bars fit on ALL mask-edge columns
#   h_ray_hit_tol_px=0         : corner-ray direction gate off (facing gate owns direction)
#   min_cov / grounding_cell   : seed coverage floor + fine contact-seed grid
#   seed_grid_ring/dilate      : tight 1-cell seed ring on the mask edge
#   reproject_evict            : spill tug-of-war + SPILL-HARD (>=33% -> direct evict)
#   depth_sweep_evict=false    : spill eviction is the active depth corrector
#   obstacle_mode=added        : publish /added_obstacles only (no /registered_scan injection)
