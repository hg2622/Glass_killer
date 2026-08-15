#!/usr/bin/env python3
"""glass_killer PINHOLE live ROS2 node — the full batch pinhole pipeline (VP trusted
corners, node-parity gates) run per frame on the live topics.

INPUT MODES (input_is_pano parameter):
  false (default): the image topic already carries a PINHOLE RGB of ANY dimension.
      Intrinsics come from fx/fy/cx/cy parameters; any of them 0 -> auto:
      cx,cy = image center, fx=fy from hfov_deg (default 100.8deg, the native
      1260x1008/f520 view used in all evaluations).
  true: the image topic carries a 360 equirectangular pano (any dim); the node
      remaps it to a pin_w x pin_h pinhole view first (the original behavior).

Strategy: rather than re-wiring the batch internals, each tick round-trips through
bsp.process_frame() itself (the exact code the evaluation ran): the frame is written
with the cloud + pose into a tmp habitat-layout dir; process_frame runs with
--save-minimal --save-planes-min; the tracker's global planes are published.

Subscribes:  <image_topic> (pinhole rgb OR pano) . /glass_killer/cloud (5s stack, viewer z-up)
             /habitat/state_estimation (pose)
Publishes:   /glass_pinhole/planes  PointCloud2 tracker planes, map frame
             /glass_pinhole/overlay bgr8 pinhole view (input passthrough)

Run:  conda run -n sam3 --no-capture-output python glass_killer_pinhole_node.py \
        [--ros-args -p image_topic:=/my/cam -p fx:=600.0 ...]
"""
import importlib.util, json, math, shutil, sys, threading
from pathlib import Path

import numpy as np
import cv2
import torch

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from geometry_msgs.msg import PoseStamped

GK_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bsp", str(GK_DIR / "glass_killer_pipeline.py"))
bsp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bsp)

# viewer z-up -> MAP/world (same chain as the batch/_cam_to_world: R_STATIC = Rz(-90), cam offset)
R_STATIC = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_STATIC = np.array([-0.12, -0.075, 0.255])

WORK = Path("/tmp/gk_pinhole_node")

# node-parity args: the TUNED pinhole configuration (matches the batch evaluation runs)
ARGV = ["--habitat-dir", str(WORK), "--out-dir", str(WORK / "out"),
        "--cached-text-features", str(GK_DIR / "sam3/prompt_features/window_glass.pt"),
        "--prompt", "glass", "window", "--student",
        "--ckpt-path", str(GK_DIR / "sam3/checkpoints/slim_2816/student_final.pt"),
        "--meta-json", str(GK_DIR / "sam3/checkpoints/slim_2816/mlp_pruned_meta.json"),
        "--mlp-hidden-dim", "2816", "--bf16", "--no-da2", "--conf-th", "0.3",
        "--no-occ-check", "--corner-curve-repair",
        "--par-360-angle", "--pinhole-par-tau-m", "0.5",
        "--no-clench-h-edge-curve", "--clench-h-ray-hit-tol-px", "0",
        "--grounding-cell-size", "6", "--track-reproject-evict",
        "--max-samples", "1", "--save-minimal", "--save-planes-min"]


def quat_to_R(x, y, z, w):
    n = (x*x + y*y + z*z + w*w) ** 0.5
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def cloud2_from_xyzrgb(xyz, stamp, frame="camera_link", rgb=(255, 200, 40)):
    """XYZRGB cloud (packed float rgb field) so RViz shows COLORED points."""
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.height, msg.width = 1, len(xyz)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate("xyz")]
    msg.fields.append(PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1))
    msg.point_step, msg.is_dense = 16, True
    msg.row_step = 16 * len(xyz)
    buf = np.zeros((len(xyz), 4), np.float32)
    buf[:, :3] = np.asarray(xyz, np.float32)
    packed = np.uint32((rgb[0] << 16) | (rgb[1] << 8) | rgb[2])
    buf[:, 3] = np.full(len(xyz), packed, np.uint32).view(np.float32)
    msg.data = buf.tobytes()
    return msg


class GlassKillerPinholeNode(Node):
    def __init__(self):
        super().__init__("glass_killer_pinhole_node")
        g = lambda n, d: self.declare_parameter(n, d).value
        self.image_topic = str(g("image_topic", "/habitat/rgb"))
        self.input_is_pano = bool(g("input_is_pano", False))
        # intrinsics for DIRECT pinhole input; 0 = auto (center principal point, fx from hfov)
        self.p_fx = float(g("fx", 0.0)); self.p_fy = float(g("fy", 0.0))
        self.p_cx = float(g("cx", 0.0)); self.p_cy = float(g("cy", 0.0))
        self.hfov_deg = float(g("hfov_deg", 100.8))       # used only when fx==0
        # pano-mode output view size (the evaluated native view)
        self.pin_w = int(g("pin_w", 1260)); self.pin_h = int(g("pin_h", 1008))

        shutil.rmtree(WORK, ignore_errors=True)
        (WORK / "out").mkdir(parents=True)

        saved = sys.argv
        try:
            sys.argv = ["gk_pinhole"] + ARGV
            self.args = bsp.parse_args()
        finally:
            sys.argv = saved

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        build_dev = "cpu" if (self.device.type == "cuda") else str(self.device)
        sam = bsp.build_sam3(self.args, build_dev)
        sam = bsp.convert_model_floating_to_bf16(sam).to(self.device)
        bsp.add_linear_input_cast_hooks(sam)
        sam.eval()
        try:
            self.processor = bsp.Sam3Processor(sam, confidence_threshold=self.args.conf_th,
                                               resolution=int(getattr(self.args, "sam_resolution", 1008)))
        except TypeError:
            self.processor = bsp.Sam3Processor(sam, confidence_threshold=self.args.conf_th)
        self.sam = sam
        self.feats = bsp.load_per_prompt_feats(self.args, self.device)
        try:
            import copy
            fa = copy.copy(self.args)
            fa.prompt = ["floor"]
            self.floor_feats = bsp.load_per_prompt_feats(fa, self.device)
        except Exception:
            self.floor_feats = []
        self.get_logger().info(
            f"SAM3 slim (pinhole, node-parity gates) ready; "
            f"mode={'pano->pinhole remap' if self.input_is_pano else 'DIRECT pinhole input (any dim)'}")

        # camera model + (pano-mode) remap maps are built LAZILY from the first image's dims
        self._cam_ready = False
        self.map_x = self.map_y = None

        self._lock = threading.Lock()
        self._img = self._cloud = self._pose = None
        self._busy = False
        self._fid = 0
        self.create_subscription(Image, self.image_topic, lambda m: self._set("_img", m), 2)
        self.create_subscription(PointCloud2, "/glass_killer/cloud", lambda m: self._set("_cloud", m), 2)
        self.create_subscription(PoseStamped, "/habitat/state_estimation", lambda m: self._set("_pose", m), 5)
        self.pub_planes = self.create_publisher(PointCloud2, "/glass_pinhole/planes", 2)
        self.pub_over = self.create_publisher(Image, "/glass_pinhole/overlay", 2)
        self.create_timer(0.05, self._tick)

    def _set(self, name, msg):
        with self._lock:
            setattr(self, name, msg)

    # ── lazy camera setup from the FIRST frame's dimensions ──────────────────
    def _setup_camera(self, img_w, img_h):
        if self.input_is_pano:
            W, H = self.pin_w, self.pin_h
            fx = fy = 0.5 * W / math.tan(math.radians(self.hfov_deg) / 2.0)
            cx, cy = W / 2.0, H / 2.0
            vv, uu = np.meshgrid(np.arange(H, dtype=np.float32),
                                 np.arange(W, dtype=np.float32), indexing="ij")
            X = (uu - cx) / fx
            Y = (vv - cy) / fy
            hori = np.sqrt(X * X + 1.0)
            self.map_x = (img_w / (2 * np.pi) * np.arctan2(X, np.ones_like(X)) + img_w / 2 + 1).astype(np.float32)
            self.map_y = (img_w / (2 * np.pi) * np.arctan(Y / hori) + img_h / 2 + 1).astype(np.float32)
        else:
            # DIRECT pinhole input: the incoming image IS the view, whatever its size
            W, H = img_w, img_h
            fx = self.p_fx if self.p_fx > 0 else 0.5 * W / math.tan(math.radians(self.hfov_deg) / 2.0)
            fy = self.p_fy if self.p_fy > 0 else fx
            cx = self.p_cx if self.p_cx > 0 else W / 2.0
            cy = self.p_cy if self.p_cy > 0 else H / 2.0
        self.cam_w, self.cam_h = int(W), int(H)
        cfg = {"camera_internal": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
               "width": int(W), "height": int(H),
               "pinhole_yaw_deg": 0.0, "pinhole_pitch_deg": 0.0}
        json.dump(cfg, open(WORK / "camera_config.json", "w"))
        bsp.set_pinhole_model(cfg)
        self._cam_ready = True
        self.get_logger().info(f"camera model set: {W}x{H} fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")

    def _tick(self):
        if self._busy:
            return
        with self._lock:
            img, cloud, pose = self._img, self._cloud, self._pose
            if img is None or cloud is None:
                return
            self._img = None
        self._busy = True
        try:
            self._process(img, cloud, pose)
        except Exception as e:
            self.get_logger().warn(f"process failed: {e}")
        finally:
            self._busy = False

    def _process(self, img_msg, cloud_msg, pose_msg):
        fid = self._fid
        self._fid += 1
        # step-aware decode: accept any dim, bgr8 or rgb8
        H, W = img_msg.height, img_msg.width
        raw = np.frombuffer(img_msg.data, np.uint8)
        img = raw[:H * img_msg.step].reshape(H, img_msg.step)[:, :W * 3].reshape(H, W, 3)
        if img_msg.encoding.lower() in ("rgb8", "rgb"):
            img = img[:, :, ::-1]
        if not self._cam_ready:
            self._setup_camera(W, H)
        pin = cv2.remap(img, self.map_x, self.map_y, cv2.INTER_LINEAR) if self.input_is_pano else img
        rgb_p = WORK / f"pinhole_{fid:06d}.jpg"
        cv2.imwrite(str(rgb_p), pin, [cv2.IMWRITE_JPEG_QUALITY, 95])

        n = cloud_msg.width * cloud_msg.height
        cl = np.frombuffer(cloud_msg.data, dtype=np.float32).reshape(n, cloud_msg.point_step // 4)[:, :3]
        ply_p = WORK / f"cloud_{fid:06d}.ply"
        hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
               "property float x\nproperty float y\nproperty float z\nend_header\n" % len(cl))
        with open(ply_p, "wb") as f:
            f.write(hdr.encode())
            np.ascontiguousarray(cl, np.float32).tofile(f)
        if pose_msg is not None:
            p, q = pose_msg.pose.position, pose_msg.pose.orientation
            (WORK / f"pose_{fid:06d}.txt").write_text(
                f"{p.x} {p.y} {p.z} {q.x} {q.y} {q.z} {q.w}\n")

        bsp.process_frame(fid, str(ply_p), str(rgb_p), self.args, self.device,
                          self.sam, self.processor, self.feats, None,
                          str(WORK / "out"), self.floor_feats, None)

        # Publish the TRACKER's current global planes (world/map frame, spill-evicted) —
        # the batch-identical persistent map, NOT the raw per-frame planes.
        tracker = bsp._PLANE_TRACKER
        n_tracks = 0
        if tracker is not None:
            parts = []
            for tp in tracker.planes:
                p0, p1 = np.asarray(tp.p0, np.float64), np.asarray(tp.p1, np.float64)
                v0 = float(tp.v0) if tp.v0 is not None else 0.0
                v1 = float(tp.v1) if tp.v1 is not None else 2.0
                corners = np.array([[p0[0], p0[1], v1], [p1[0], p1[1], v1],
                                    [p1[0], p1[1], v0], [p0[0], p0[1], v0]], np.float32)
                parts.append(bsp._make_plane_patch_from_quad_corners(corners, 36, 36))
            n_tracks = len(parts)
            pts = np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, 3), np.float32)
            self.pub_planes.publish(cloud2_from_xyzrgb(pts, img_msg.header.stamp, frame="map"))
        if fid % 10 == 0:
            self.get_logger().info(f"frame {fid}: tracker planes={n_tracks} "
                                   f"pose={'ok' if pose_msg else 'MISSING (tracker stays cam-local!)'}")
        o = Image(height=self.cam_h, width=self.cam_w, encoding="bgr8",
                  step=3 * self.cam_w, data=np.ascontiguousarray(pin).tobytes())
        o.header = img_msg.header
        self.pub_over.publish(o)
        # keep the workdir small
        for pth in (rgb_p, ply_p):
            pth.unlink(missing_ok=True)
        shutil.rmtree(WORK / "out" / f"frame_{fid:06d}", ignore_errors=True)


def main():
    rclpy.init()
    rclpy.spin(GlassKillerPinholeNode())


if __name__ == "__main__":
    main()
