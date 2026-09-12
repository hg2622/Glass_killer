#!/usr/bin/env python3
"""Interactive GT glass-plane annotator for Glass_killer real-test captures.

Loads per-frame clouds in the SHARED WORLD frame (via saved poses), shows the
frame's RGB top-left, lets you pick 3D points and fit gravity-vertical plane
rectangles, adjust them, and save to <root>/gts/.

Supports both capture layouts (auto-detected):
  frame dirs : <root>/NNNNNN/NNNNNN_cloud.ply + NNNNNN_image.png + poses.csv   (monoGlassSaver)
  flat       : <root>/cloud_%06d.ply + rgb_%06d.png|jpg + pose_%06d.txt        (realTestSaver)

Controls:
  Ctrl + left-click   pick a point on the cloud (snaps to nearest cloud point)
  F                   fit vertical plane rect from picked points (>= 2 picks)
  J / L               rotate plane -/+ 1 deg about vertical axis
  I / K               move plane +/- 2 cm along its normal
  U / O               shrink / grow width by 5 cm
  T / G               top edge up / down 5 cm
  B / V               bottom edge up / down 5 cm
  S                   SAVE current plane -> <root>/gts/gt_planes.json (+ ply), then clear
  D                   mark last-saved plane DYNAMIC starting at the current IMG frame;
                      press D again (at a later frame) to END its active window.
                      Eval uses a dynamic plane as GT only inside [start, end).
  C                   clear current picks / unsaved plane
  Z                   remove the LAST picked point
  W                   delete the LAST saved plane
  R                   restore the most recently deleted plane (undo delete)
  E                   cycle the RECORDED-RUN overlay (canonical_run_*/planes_run.json):
                      off -> ALIVE planes (azure) -> +EVICTED (red). Shows a recall/
                      precision/F1 score of the alive planes vs the saved GT. The run is
                      rigidly anchored to this scene via trajectory ICP.
  Left / Right arrow  previous / next frame (stride, default 5)
  Q                   quit

Usage:
  conda run -n da2 python annotate_gt.py --root /home/all/MonoGlass3D/monoglass_output [--stride 5]
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import cv2

# ── world transform (same as stack_world_ply.py / Glass_killer batch) ──
R_STATIC = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
T_STATIC = np.array([-0.12, -0.075, 0.255], dtype=np.float64)


def quat_to_R(qx, qy, qz, qw):
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def viewer_to_world(P, R_body, T):
    P = np.asarray(P, np.float64).reshape(-1, 3)
    return (P @ R_STATIC.T + T_STATIC) @ R_body.T + T


def discover_frames(root: Path):
    """-> list of dicts {fid, cloud, img, pose:(R,T)} sorted by fid."""
    frames = []
    dir_frames = sorted(d for d in root.iterdir() if d.is_dir() and d.name.isdigit())
    if dir_frames:  # monoGlassSaver layout
        poses = {}
        with open(root / "poses.csv") as f:
            for row in csv.DictReader(f):
                poses[int(row["frame"])] = (
                    quat_to_R(float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])),
                    np.array([float(row["x"]), float(row["y"]), float(row["z"])], np.float64))
        for d in dir_frames:
            fid = int(d.name)
            cloud = d / f"{d.name}_cloud.ply"
            img = d / f"{d.name}_image.png"
            cfg = d / f"{d.name}_camera_config.json"
            if cloud.exists() and fid in poses:
                frames.append({"fid": fid, "cloud": cloud,
                               "img": img if img.exists() else None,
                               "cfg": cfg if cfg.exists() else None,
                               "pose": poses[fid]})
    else:  # realTestSaver flat layout
        for cloud in sorted(root.glob("cloud_*.ply")):
            fid = int(cloud.stem.split("_")[1])
            pose_fp = root / f"pose_{fid:06d}.txt"
            if not pose_fp.exists():
                continue
            v = [float(x) for x in pose_fp.read_text().split()]
            pose = (quat_to_R(v[3], v[4], v[5], v[6]), np.array(v[:3], np.float64))
            img = None
            for name in (f"rgb_{fid:06d}.png", f"rgb_{fid:06d}.jpg",
                         f"pinhole_{fid:06d}.png", f"pinhole_{fid:06d}.jpg"):
                if (root / name).exists():
                    img = root / name
                    break
            frames.append({"fid": fid, "cloud": cloud, "img": img, "cfg": None, "pose": pose})
    return frames


def make_align_overlay(bgr, cloud_viewer, cfg, rmax=13.0):
    """RGB + lidar points colored by distance (jet, 0.5..rmax m). cfg = pinhole intrinsics
    dict (dir layout) or None -> equirectangular pano projection (flat layout)."""
    H, W = bgr.shape[:2]
    P = np.asarray(cloud_viewer, np.float64)
    if len(P) == 0:
        return bgr.copy()
    # viewer z-up -> camera (x right, y down, z fwd)
    cam = np.stack([P[:, 0], -P[:, 2], P[:, 1]], axis=1)
    r = np.linalg.norm(cam, axis=1)
    if cfg is not None:
        fx = cfg["camera_internal"]["fx"]; fy = cfg["camera_internal"]["fy"]
        cx = cfg["camera_internal"]["cx"]; cy = cfg["camera_internal"]["cy"]
        yaw = np.radians(float(cfg.get("pinhole_yaw_deg", 0.0)))
        pit = np.radians(float(cfg.get("pinhole_pitch_deg", 0.0)))
        cyw, syw = np.cos(yaw), np.sin(yaw)
        cpt, spt = np.cos(pit), np.sin(pit)
        R = np.array([[cyw, syw * spt, syw * cpt],
                      [0.0, cpt, -spt],
                      [-syw, cyw * spt, cyw * cpt]])
        pin = cam @ R  # p_pin = R^T @ p_cam (row-vector form)
        z = pin[:, 2]
        ok = z > 0.05
        u = (fx * pin[:, 0] / np.where(ok, z, 1) + cx)
        v = (fy * pin[:, 1] / np.where(ok, z, 1) + cy)
    else:  # equirect pano, same convention as the saver nodes
        hori = np.sqrt(cam[:, 0] ** 2 + cam[:, 2] ** 2)
        u = W / (2 * np.pi) * np.arctan2(cam[:, 0], cam[:, 2]) + W / 2 + 1
        v = W / (2 * np.pi) * np.arctan(cam[:, 1] / (hori + 1e-6)) + H / 2 + 1
        ok = np.ones(len(cam), bool)
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W - 1) & (vi >= 0) & (vi < H - 1) & np.isfinite(r)
    ui, vi, r = ui[ok], vi[ok], r[ok]
    t = np.clip((r - 0.5) / (rmax - 0.5), 0, 1)
    colors = cv2.applyColorMap((t * 255).astype(np.uint8).reshape(-1, 1),
                               cv2.COLORMAP_JET).reshape(-1, 3)
    order = np.argsort(r)[::-1]  # far first, near paints over
    ui, vi, colors = ui[order], vi[order], colors[order]
    out = bgr.copy()
    for du in (0, 1):
        for dv in (0, 1):  # 2x2 dots
            out[vi + dv, ui + du] = colors
    return out


def z_colormap(z):
    """Height -> pleasant color ramp (dark blue .. yellow), pure numpy."""
    z = np.asarray(z, np.float32)
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    anchors = np.array([[0.15, 0.2, 0.5], [0.1, 0.6, 0.7], [0.3, 0.75, 0.3],
                        [0.9, 0.85, 0.2]], np.float32)
    idx = t * (len(anchors) - 1)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, len(anchors) - 1)
    w = (idx - i0)[:, None]
    return anchors[i0] * (1 - w) + anchors[i1] * w


class PlaneRect:
    """Gravity-vertical rectangle: horizontal center (cx,cy), yaw dir, width, z0..z1."""

    def __init__(self, cx, cy, yaw, width, z0, z1):
        self.cx, self.cy, self.yaw, self.width, self.z0, self.z1 = cx, cy, yaw, width, z0, z1

    @staticmethod
    def fit(pts):
        pts = np.asarray(pts, np.float64)
        xy = pts[:, :2]
        c = xy.mean(axis=0)
        X = xy - c
        # principal horizontal direction (2x2 PCA)
        cov = X.T @ X
        w, V = np.linalg.eigh(cov)
        d = V[:, np.argmax(w)]
        s = X @ d
        cxy = c + d * (s.min() + s.max()) / 2.0
        return PlaneRect(cxy[0], cxy[1], float(np.arctan2(d[1], d[0])),
                         float(s.max() - s.min()), float(pts[:, 2].min()), float(pts[:, 2].max()))

    def corners(self):
        d = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])
        c = np.array([self.cx, self.cy, 0.0])
        h = self.width / 2.0
        tl = c - d * h + [0, 0, self.z1]
        tr = c + d * h + [0, 0, self.z1]
        br = c + d * h + [0, 0, self.z0]
        bl = c - d * h + [0, 0, self.z0]
        return np.array([tl, tr, br, bl])

    def normal(self):
        return np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])

    def mesh(self, color):
        cs = self.corners()
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(cs)
        m.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]])
        m.paint_uniform_color(color)
        m.compute_vertex_normals()
        return m


class App:
    MAT_PT = None

    def __init__(self, root: Path, stride: int, voxel: float, start_plane: int = -1,
                 run: str = ""):
        self.root = root
        self._run_arg = run            # explicit canonical_run dir / planes_run.json (else auto)
        self._run = None               # loaded run ledger (E key overlay)
        self._run_loaded = False
        self._run_mode = 0             # 0 off | 1 alive | 2 alive+evicted
        self.gts_dir = root / "gts"
        self.gts_dir.mkdir(exist_ok=True)
        self.frames = discover_frames(root)
        if not self.frames:
            raise RuntimeError(f"No frames found in {root}")
        self.stride = max(1, stride)
        self.voxel = voxel
        self.idx = 0
        self.cloud_pts = None      # (N,3) world
        self.sel = []              # picked world points
        self.plane = None          # current unsaved PlaneRect
        self.saved = []            # list of dicts from gt_planes.json
        self.sel_gt = None         # index of selected SAVED plane (Shift+click), for deletion
        self.img_idx = 0           # image-pair browse index (',' '.') — independent of 3D frame
        self.bad = set()           # fids marked as badly aligned -> gts/bad_frames.json
        self._trash = []           # deleted plane recs this session (R = restore last)
        self._load_saved()
        self._load_bad()
        # --start-plane: open on the frame where that saved plane was annotated and pre-select it
        self._start_center = None
        if start_plane >= 0:
            hit = next((i for i, r in enumerate(self.saved)
                        if int(r.get("id", -1)) == int(start_plane)), None)
            if hit is None:
                print(f"[start-plane] no saved plane with id={start_plane} "
                      f"(have: {sorted(int(r.get('id', -1)) for r in self.saved)})")
            else:
                rec = self.saved[hit]
                want = int(rec.get("frame", 0))
                self.idx = int(np.argmin([abs(f["fid"] - want) for f in self.frames]))
                self.sel_gt = hit
                self._start_center = np.asarray(rec["corners_world"], np.float64).mean(0)
                print(f"[start-plane] id={start_plane} -> frame fid={self.frames[self.idx]['fid']} "
                      f"(annotated at {want}), plane pre-selected")

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            f"GT annotator - {root.name}", 1600, 1000)
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background([0.08, 0.08, 0.10, 1.0])
        self.window.add_child(self.widget)

        self.img_widget = gui.ImageWidget()
        self.window.add_child(self.img_widget)
        self.align_widget = gui.ImageWidget()
        self.window.add_child(self.align_widget)
        self.img_aspect = 504.0 / 630.0  # h/w, updated on first image load
        self.status = gui.Label("")
        self.status.text_color = gui.Color(1, 1, 0.6)
        self.window.add_child(self.status)

        self.window.set_on_layout(self._on_layout)
        self.widget.set_on_mouse(self._on_mouse)
        self.widget.set_on_key(self._on_key)

        self.mat_cloud = rendering.MaterialRecord()
        self.mat_cloud.shader = "defaultUnlit"
        self.mat_cloud.point_size = 2.5
        self.mat_mesh = rendering.MaterialRecord()
        self.mat_mesh.shader = "defaultLitTransparency"
        self.mat_mesh.base_color = [0.3, 0.9, 0.4, 0.45]
        self.mat_mesh_cur = rendering.MaterialRecord()
        self.mat_mesh_cur.shader = "defaultLitTransparency"
        self.mat_mesh_cur.base_color = [0.35, 0.55, 1.0, 0.55]
        self.mat_mesh_sel = rendering.MaterialRecord()
        self.mat_mesh_sel.shader = "defaultLitTransparency"
        self.mat_mesh_sel.base_color = [1.0, 0.55, 0.15, 0.65]
        self.mat_mesh_dyn = rendering.MaterialRecord()          # dynamic, window CLOSED
        self.mat_mesh_dyn.shader = "defaultLitTransparency"
        self.mat_mesh_dyn.base_color = [0.15, 0.8, 0.9, 0.25]   # cyan, very transparent
        self.mat_mesh_dyn_open = rendering.MaterialRecord()     # dynamic, window OPEN (armed)
        self.mat_mesh_dyn_open.shader = "defaultLitTransparency"
        self.mat_mesh_dyn_open.base_color = [0.9, 0.2, 0.9, 0.6]  # magenta, solid = armed
        self.mat_sel = rendering.MaterialRecord()
        self.mat_sel.shader = "defaultUnlit"
        self.mat_run = rendering.MaterialRecord()               # recorded-run ALIVE planes
        self.mat_run.shader = "defaultLitTransparency"
        self.mat_run.base_color = [0.25, 0.6, 1.0, 0.45]
        self.mat_run_ev = rendering.MaterialRecord()            # recorded-run EVICTED planes
        self.mat_run_ev.shader = "defaultLitTransparency"
        self.mat_run_ev.base_color = [1.0, 0.25, 0.2, 0.30]

        self._load_frame(reset_camera=True)
        self._redraw_saved()
        if self._start_center is not None:
            # aim the camera at the selected plane: eye pulled back toward the robot + raised
            _, T = self.frames[self.idx]["pose"]
            c = self._start_center
            back = T - c
            n = np.linalg.norm(back[:2])
            back = back / n * max(6.0, n) if n > 1e-6 else np.array([6.0, 0.0, 0.0])
            eye = c + back + np.array([0.0, 0.0, 4.0])
            self.widget.look_at(c.astype(np.float32), eye.astype(np.float32),
                                np.array([0.0, 0.0, 1.0], np.float32))

    # ── layout: RGB image top-left, status bar bottom ──
    def _on_layout(self, ctx):
        r = self.window.content_rect
        self.widget.frame = r
        w = 505
        h = int(w * self.img_aspect)
        self.img_widget.frame = gui.Rect(r.x + 8, r.y + 8, w, h)
        self.align_widget.frame = gui.Rect(r.x + 8, r.y + 8 + h + 6, w, h)
        self.status.frame = gui.Rect(r.x + 8, r.get_bottom() - 58, r.width - 16, 50)

    def _set_status(self):
        f = self.frames[self.idx]
        fi = self.frames[self.img_idx]
        p = ""
        if self.plane is not None:
            n = self.plane.normal()
            p = (f" | PLANE w={self.plane.width:.2f}m h={self.plane.z1 - self.plane.z0:.2f}m "
                 f"yaw={np.degrees(self.plane.yaw):.1f} n=({n[0]:+.2f},{n[1]:+.2f})")
        bad_tag = "  ** BAD **" if fi["fid"] in self.bad else ""
        dyn = ""
        for r in self.saved:
            if r.get("dynamic") and r.get("frame_end") is None:
                dyn = (f"  | DYN #{r['id']} ARMED from {r['frame_start']:06d} "
                       "-> go to its END frame, press D")
        msg = f"  | {self._msg}" if getattr(self, "_msg", "") else ""
        self.status.text = (
            f"3D frame {f['fid']:06d} [{self.idx + 1}/{len(self.frames)}]  "
            f"IMG frame {fi['fid']:06d}{bad_tag}  bad_marked={len(self.bad)}  "
            f"picks={len(self.sel)}  saved_gt={len(self.saved)}{p}{dyn}{msg}\n"
            "Ctrl+click pick | F fit | J/L rot | I/K push | U/O width | T/G top | B/V bottom | "
            "S save | C clear | Z undo pick | W del last plane | R undelete | Shift+click+X delete GT | "
            "D dynamic start/end | E run overlay+score | arrows 3D+img | , . img only | "
            "M mark bad | Q quit")
        self.window.set_needs_layout()

    # ── data ──
    def _load_saved(self):
        jf = self.gts_dir / "gt_planes.json"
        if jf.exists():
            self.saved = json.loads(jf.read_text()).get("planes", [])
            print(f"Loaded {len(self.saved)} existing GT planes from {jf}")

    def _load_bad(self):
        jf = self.gts_dir / "bad_frames.json"
        if jf.exists():
            self.bad = set(json.loads(jf.read_text()).get("bad_frames", []))
            print(f"Loaded {len(self.bad)} bad-frame marks from {jf}")

    def _save_bad(self):
        (self.gts_dir / "bad_frames.json").write_text(
            json.dumps({"root": str(self.root), "bad_frames": sorted(self.bad)}, indent=1))

    def _update_images(self):
        """Refresh the RGB + align pair for self.img_idx (does NOT touch the 3D cloud)."""
        f = self.frames[self.img_idx]
        if f["img"] is None:
            return
        bgr = cv2.imread(str(f["img"]))
        self.img_aspect = bgr.shape[0] / bgr.shape[1]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.img_widget.update_image(o3d.geometry.Image(rgb))

        pcd = o3d.io.read_point_cloud(str(f["cloud"]))
        cfg = json.loads(f["cfg"].read_text()) if f["cfg"] else None
        align = make_align_overlay(bgr, np.asarray(pcd.points), cfg)
        align_rgb = np.ascontiguousarray(cv2.cvtColor(align, cv2.COLOR_BGR2RGB))
        self.align_widget.update_image(o3d.geometry.Image(align_rgb))
        self._set_status()

    def _load_frame(self, reset_camera=False):
        f = self.frames[self.idx]
        pcd = o3d.io.read_point_cloud(str(f["cloud"]))
        pts = viewer_to_world(np.asarray(pcd.points), *f["pose"])
        if self.voxel > 0:
            key = np.floor(pts / self.voxel).astype(np.int64)
            _, ui = np.unique(key, axis=0, return_index=True)
            pts = pts[np.sort(ui)]
        self.cloud_pts = pts
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.colors = o3d.utility.Vector3dVector(z_colormap(pts[:, 2]))
        for name in ("cloud",):
            if self.widget.scene.has_geometry(name):
                self.widget.scene.remove_geometry(name)
        self.widget.scene.add_geometry("cloud", pc, self.mat_cloud)

        self.img_idx = self.idx
        self._update_images()
        self._draw_robot()

        if reset_camera:
            bbox = pc.get_axis_aligned_bounding_box()
            self.widget.setup_camera(60.0, bbox, bbox.get_center())
        self._set_status()

    def _draw_robot(self):
        """Magenta arrow at the robot position pointing along its heading (body +x in world)."""
        R_body, T = self.frames[self.idx]["pose"]
        fwd = R_body @ np.array([1.0, 0.0, 0.0])
        n = np.linalg.norm(fwd)
        if n < 1e-9:
            return
        fwd = fwd / n
        arrow = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.04, cone_radius=0.09,
            cylinder_height=0.45, cone_height=0.2)
        arrow.paint_uniform_color([1.0, 0.2, 0.9])
        arrow.compute_vertex_normals()
        # rotate arrow's +z onto fwd
        z = np.array([0.0, 0.0, 1.0])
        c = float(np.clip(z @ fwd, -1.0, 1.0))
        axis = np.cross(z, fwd)
        an = np.linalg.norm(axis)
        if an > 1e-9:
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis / an * np.arccos(c))
            arrow.rotate(R, center=(0, 0, 0))
        elif c < 0:  # fwd == -z
            arrow.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0]),
                         center=(0, 0, 0))
        arrow.translate(T + np.array([0.0, 0.0, 0.15]))
        # small sphere marking the robot base
        base = o3d.geometry.TriangleMesh.create_sphere(0.07)
        base.translate(T + np.array([0.0, 0.0, 0.15]))
        base.paint_uniform_color([1.0, 0.2, 0.9])
        for name in ("robot_arrow", "robot_base"):
            if self.widget.scene.has_geometry(name):
                self.widget.scene.remove_geometry(name)
        self.widget.scene.add_geometry("robot_arrow", arrow, self.mat_sel)
        self.widget.scene.add_geometry("robot_base", base, self.mat_sel)

    def _redraw_sel(self):
        # remove old spheres
        i = 0
        while self.widget.scene.has_geometry(f"sel{i}"):
            self.widget.scene.remove_geometry(f"sel{i}")
            i += 1
        for i, p in enumerate(self.sel):
            s = o3d.geometry.TriangleMesh.create_sphere(0.035)
            s.translate(p)
            s.paint_uniform_color([1.0, 0.15, 0.15])
            self.widget.scene.add_geometry(f"sel{i}", s, self.mat_sel)

    def _redraw_plane(self):
        if self.widget.scene.has_geometry("cur_plane"):
            self.widget.scene.remove_geometry("cur_plane")
        if self.plane is not None:
            self.widget.scene.add_geometry("cur_plane",
                                           self.plane.mesh([0.35, 0.55, 1.0]),
                                           self.mat_mesh_cur)
        self._set_status()

    def _redraw_saved(self):
        i = 0
        while self.widget.scene.has_geometry(f"gt{i}"):
            self.widget.scene.remove_geometry(f"gt{i}")
            i += 1
        for i, rec in enumerate(self.saved):
            cs = np.asarray(rec["corners_world"])
            pr = PlaneRect.fit(cs)  # rebuild rect from corners (exact for our quads)
            if i == self.sel_gt:
                self.widget.scene.add_geometry(f"gt{i}", pr.mesh([1.0, 0.55, 0.15]), self.mat_mesh_sel)
            elif rec.get("dynamic") and rec.get("frame_end") is None:
                # ARMED: window still open -> solid magenta (press D to close it)
                self.widget.scene.add_geometry(f"gt{i}", pr.mesh([0.9, 0.2, 0.9]), self.mat_mesh_dyn_open)
            elif rec.get("dynamic"):
                # dynamic with a closed window -> faint cyan
                self.widget.scene.add_geometry(f"gt{i}", pr.mesh([0.15, 0.8, 0.9]), self.mat_mesh_dyn)
            else:
                self.widget.scene.add_geometry(f"gt{i}", pr.mesh([0.3, 0.9, 0.4]), self.mat_mesh)

    # ── recorded-run overlay (E key) ──
    @staticmethod
    def _quad_mesh(cs, color):
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(np.asarray(cs, np.float64))
        m.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]])
        m.paint_uniform_color(color)
        m.compute_vertex_normals()
        return m

    def _load_run(self):
        """Load the live run's plane ledger (canonical_run_*/planes_run.json: ever + evicted)
        and rigidly anchor it to THIS scene's world via trajectory ICP (same bag -> same
        physical path; only the SLAM anchor differs, usually by centimeters)."""
        if self._run_loaded:
            return self._run is not None
        self._run_loaded = True
        if self._run_arg:
            jf = Path(self._run_arg)
            if jf.is_dir():
                jf = jf / "planes_run.json"
        else:
            cand = sorted(self.root.glob("canonical_run_*/planes_run.json"),
                          key=lambda p: p.stat().st_mtime)
            jf = cand[-1] if cand else None
        if jf is None or not jf.exists():
            print(f"[run] no canonical_run_*/planes_run.json under {self.root}")
            return False
        j = json.loads(jf.read_text())
        ever, evicted = j.get("ever", []), j.get("evicted", [])
        ev_pids = {int(e["pid"]) for e in evicted}
        # rigid run->scene anchor from the trajectories (partial-overlap-safe: ICP)
        R, t, note = np.eye(3), np.zeros(3), "identity (no trajectory)"
        tf = jf.parent / "trajectory.txt"
        try:
            run_tr = np.loadtxt(tf, skiprows=1)[:, 1:4]
            scene_tr = np.asarray([f["pose"][1] for f in self.frames], np.float64)
            src = o3d.geometry.PointCloud()
            src.points = o3d.utility.Vector3dVector(run_tr)
            dst = o3d.geometry.PointCloud()
            dst.points = o3d.utility.Vector3dVector(scene_tr)
            reg = o3d.pipelines.registration.registration_icp(
                src, dst, 1.0, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint())
            T4 = np.asarray(reg.transformation)
            R, t = T4[:3, :3].copy(), T4[:3, 3].copy()
            note = f"traj-ICP rmse={reg.inlier_rmse:.3f}m fit={reg.fitness:.2f}"
        except Exception as e:
            note = f"identity (traj align failed: {e})"

        def _quad(e):
            a, b = np.asarray(e["p0"], np.float64), np.asarray(e["p1"], np.float64)
            v0, v1 = float(e["v0"]), float(e["v1"])
            q = np.array([[a[0], a[1], v1], [b[0], b[1], v1],
                          [b[0], b[1], v0], [a[0], a[1], v0]])   # TL,TR,BR,BL like GT recs
            return q @ R.T + t

        self._run = {"src": jf.parent.name,
                     "alive": [dict(e, quad=_quad(e)) for e in ever
                               if int(e["pid"]) not in ev_pids],
                     "evicted": [dict(e, quad=_quad(e)) for e in evicted],
                     "note": note}
        print(f"[run] {jf.parent.name}: {len(self._run['alive'])} alive + "
              f"{len(self._run['evicted'])} evicted planes  ({note})")
        return True

    def _redraw_run(self):
        for pre in ("run", "runev"):
            i = 0
            while self.widget.scene.has_geometry(f"{pre}{i}"):
                self.widget.scene.remove_geometry(f"{pre}{i}")
                i += 1
        if self._run is None or self._run_mode == 0:
            return
        for i, e in enumerate(self._run["alive"]):
            self.widget.scene.add_geometry(f"run{i}",
                                           self._quad_mesh(e["quad"], [0.25, 0.6, 1.0]),
                                           self.mat_run)
        if self._run_mode == 2:
            for i, e in enumerate(self._run["evicted"]):
                self.widget.scene.add_geometry(f"runev{i}",
                                               self._quad_mesh(e["quad"], [1.0, 0.25, 0.2]),
                                               self.mat_run_ev)

    def _score_run(self):
        """Quick GT-vs-run score on the ALIVE planes: a GT plane counts DETECTED when >=50%
        of its span lies within 0.5 m / 20 deg of some alive plane; an alive plane counts
        CORRECT when >=50% of its span lies near some GT (dynamic windows ignored)."""
        if not self.saved:
            return "score: no GT saved yet"
        TOL, ATOL = 0.5, np.radians(20.0)

        def segs(quads):
            return [(np.asarray(q, np.float64)[0, :2], np.asarray(q, np.float64)[1, :2])
                    for q in quads]

        def cover(seg_list, a, b):
            P = a[None] + (b - a)[None] * np.linspace(0, 1, 21)[:, None]
            th = np.arctan2(*(b - a)[::-1])
            best = np.full(len(P), np.inf)
            for c, d in seg_list:
                dy = np.arctan2(*(d - c)[::-1]) - th
                if abs((dy + np.pi / 2) % np.pi - np.pi / 2) > ATOL:   # undirected yaw diff
                    continue
                ab = d - c
                tt = np.clip(((P - c) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
                best = np.minimum(best, np.linalg.norm(P - (c + tt[:, None] * ab), axis=1))
            return float((best <= TOL).mean())

        alive = segs([e["quad"] for e in self._run["alive"]])
        gts = segs([r["corners_world"] for r in self.saved])
        det = sum(cover(alive, a, b) >= 0.5 for a, b in gts)
        cor = sum(cover(gts, a, b) >= 0.5 for a, b in alive)
        rec = det / max(1, len(gts))
        prec = cor / max(1, len(alive))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return (f"score: recall {det}/{len(gts)}={rec:.2f}  "
                f"precision {cor}/{len(alive)}={prec:.2f}  F1={f1:.2f}  (0.5m/20deg)")

    # ── persistence ──
    def _save_current(self):
        if self.plane is None:
            print("No fitted plane to save (press F first)")
            return
        rec = {
            "id": len(self.saved),
            "frame": self.frames[self.idx]["fid"],
            "corners_world": self.plane.corners().tolist(),
            "normal_world": self.plane.normal().tolist(),
            "label": "glass",
        }
        self.saved.append(rec)
        self._save_json()
        self._write_gt_ply()
        print(f"Saved GT plane #{rec['id']} (frame {rec['frame']:06d}) -> {self.gts_dir}/gt_planes.json")
        self.plane = None
        self.sel = []
        self._redraw_sel()
        self._redraw_plane()
        self._redraw_saved()

    def _save_json(self):
        # rolling backup of the CURRENT file before every overwrite (keeps last 50)
        jf = self.gts_dir / "gt_planes.json"
        if jf.exists() and jf.stat().st_size > 90:  # don't back up an empty list
            bdir = self.gts_dir / "backups"
            bdir.mkdir(exist_ok=True)
            n = len(list(bdir.glob("gt_planes_*.json")))
            (bdir / f"gt_planes_{n:04d}.json").write_text(jf.read_text())
            old = sorted(bdir.glob("gt_planes_*.json"))
            for f in old[:-50]:
                f.unlink()
        jf.write_text(json.dumps({"root": str(self.root), "planes": self.saved}, indent=1))

    def _toggle_dynamic(self):
        """D key. First press: mark last-saved (or Shift-selected) plane dynamic, active
        from the current IMG frame. Second press: close its window at the current frame."""
        fid = self.frames[self.img_idx]["fid"]
        open_recs = [r for r in self.saved if r.get("dynamic") and r.get("frame_end") is None]
        if open_recs:
            rec = open_recs[0]
            if fid <= rec["frame_start"]:
                self._msg = (f"D refused: end frame {fid:06d} must be AFTER start "
                             f"{rec['frame_start']:06d} — navigate forward ('.') first")
                print(self._msg)
                self._set_status()
                return
            rec["frame_end"] = fid
            self._save_json()
            self._msg = (f"DYN #{rec['id']} window CLOSED "
                         f"[{rec['frame_start']:06d}, {fid:06d}) — now faint cyan")
        else:
            if not self.saved:
                self._msg = "D refused: no saved plane (press S first)"
                print(self._msg)
                self._set_status()
                return
            rec = self.saved[self.sel_gt] if self.sel_gt is not None else self.saved[-1]
            if rec.get("dynamic"):
                # already dynamic (closed): RE-ARM keeping its original start
                rec["frame_end"] = None
                self._msg = (f"DYN #{rec['id']} RE-ARMED (start kept at "
                             f"{rec['frame_start']:06d}) — press D at its END frame")
            else:
                rec["dynamic"] = True
                rec["frame_start"] = fid
                rec["frame_end"] = None
                self._msg = (f"DYN #{rec['id']} ARMED from {fid:06d} (magenta) "
                             "— press D again at its END frame")
            self._save_json()
        print(self._msg)
        self._redraw_saved()
        self._set_status()

    def _write_gt_ply(self):
        """All saved quads sampled as green points -> gts/gt_planes.ply (CloudCompare-friendly)."""
        pts_all = []
        for rec in self.saved:
            tl, tr, br, bl = [np.asarray(c) for c in rec["corners_world"]]
            n_u = max(2, int(np.linalg.norm(tr - tl) / 0.03))
            n_v = max(2, int(np.linalg.norm(bl - tl) / 0.03))
            u = np.linspace(0, 1, n_u)[:, None, None]
            v = np.linspace(0, 1, n_v)[None, :, None]
            grid = (tl * (1 - u) + tr * u) * (1 - v) + (bl * (1 - u) + br * u) * v
            pts_all.append(grid.reshape(-1, 3))
        if not pts_all:
            return
        pts = np.concatenate(pts_all)
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.paint_uniform_color([0.2, 0.9, 0.35])
        o3d.io.write_point_cloud(str(self.gts_dir / "gt_planes.ply"), pc)

    # ── events ──
    def _pick_at(self, ex, ey, radius_px=12.0):
        """Synchronous CPU picking: project the whole cloud with the current camera
        and return the cloud point nearest the click (front-most within radius)."""
        fr = self.widget.frame
        x = ex - fr.x
        y = ey - fr.y
        W, H = fr.width, fr.height
        view = np.asarray(self.widget.scene.camera.get_view_matrix(), np.float64)
        proj = np.asarray(self.widget.scene.camera.get_projection_matrix(), np.float64)
        P = self.cloud_pts
        Ph = np.concatenate([P, np.ones((len(P), 1))], axis=1)
        clip = Ph @ (proj @ view).T
        w = clip[:, 3]
        front = w > 1e-6
        ndc = clip[front, :3] / w[front, None]
        sx = (ndc[:, 0] * 0.5 + 0.5) * W
        sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * H
        d2 = (sx - x) ** 2 + (sy - y) ** 2
        near = d2 < radius_px ** 2
        if not near.any():
            return None
        # among pixels under the cursor, take the front-most point (smallest view depth)
        idx_front = np.where(front)[0][near]
        depth = w[idx_front]
        return P[idx_front[np.argmin(depth)]]

    def _click_ray(self, ex, ey):
        """World-space ray (origin, dir) through a window click."""
        fr = self.widget.frame
        x = ex - fr.x
        y = ey - fr.y
        ndc_x = (x / fr.width) * 2.0 - 1.0
        ndc_y = (1.0 - y / fr.height) * 2.0 - 1.0
        view = np.asarray(self.widget.scene.camera.get_view_matrix(), np.float64)
        proj = np.asarray(self.widget.scene.camera.get_projection_matrix(), np.float64)
        inv = np.linalg.inv(proj @ view)
        p0 = inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        p1 = inv @ np.array([ndc_x, ndc_y, 1.0, 1.0])
        p0 = p0[:3] / p0[3]
        p1 = p1[:3] / p1[3]
        d = p1 - p0
        return p0, d / np.linalg.norm(d)

    def _pick_saved_plane(self, ex, ey):
        """Index of the nearest saved quad hit by the click ray, or None."""
        o, d = self._click_ray(ex, ey)
        best_t, best_i = np.inf, None
        for i, rec in enumerate(self.saved):
            tl, tr, br, bl = [np.asarray(c, np.float64) for c in rec["corners_world"]]
            u = tr - tl
            v = bl - tl
            n = np.cross(u, v)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            denom = d @ n
            if abs(denom) < 1e-9:
                continue
            t = ((tl - o) @ n) / denom
            if t <= 0 or t >= best_t:
                continue
            p = o + t * d
            a = (p - tl) @ u / (u @ u)
            b = (p - tl) @ v / (v @ v)
            if -0.02 <= a <= 1.02 and -0.02 <= b <= 1.02:
                best_t, best_i = t, i
        return best_i

    def _on_mouse(self, e):
        if (e.type == gui.MouseEvent.Type.BUTTON_DOWN
                and e.is_button_down(gui.MouseButton.LEFT)):
            if e.is_modifier_down(gui.KeyModifier.CTRL):
                p = self._pick_at(e.x, e.y)
                if p is not None:
                    self.sel.append(p)
                    self._redraw_sel()
                    self._set_status()
                return gui.Widget.EventCallbackResult.HANDLED
            if e.is_modifier_down(gui.KeyModifier.SHIFT):
                hit = self._pick_saved_plane(e.x, e.y)
                self.sel_gt = hit  # None = deselect
                self._redraw_saved()
                self._set_status()
                return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    def _undo_last_pick(self):
        """Z: remove the most recently picked point."""
        if not self.sel:
            self._msg = "Z: no picked points to remove"
        else:
            self.sel.pop()
            self._msg = f"Z: removed last pick ({len(self.sel)} left)"
            self._redraw_sel()
        print(self._msg)
        self._set_status()

    def _delete_last_plane(self):
        """W: delete the most recently SAVED plane."""
        if not self.saved:
            self._msg = "W: no saved planes to delete"
            print(self._msg)
            self._set_status()
            return
        self.sel_gt = len(self.saved) - 1
        self._delete_selected_gt()
        self._msg = "W: deleted last saved plane"
        self._set_status()

    def _restore_deleted(self):
        """R: bring back the most recently deleted plane (this session)."""
        if not self._trash:
            self._msg = "R: nothing to restore"
            print(self._msg)
            self._set_status()
            return
        rec = self._trash.pop()
        rec["id"] = len(self.saved)
        self.saved.append(rec)
        self._save_json()
        self._write_gt_ply()
        self._msg = f"R: restored plane as #{rec['id']} ({len(self._trash)} more in trash)"
        print(self._msg)
        self._redraw_saved()
        self._set_status()

    def _delete_selected_gt(self):
        if self.sel_gt is None:
            print("No GT plane selected (Shift+click one first)")
            return
        rec = self.saved.pop(self.sel_gt)
        self._trash.append(rec)          # R restores the most recent
        for i, r in enumerate(self.saved):
            r["id"] = i
        self.sel_gt = None
        self._save_json()
        self._write_gt_ply()
        if not self.saved and (self.gts_dir / "gt_planes.ply").exists():
            (self.gts_dir / "gt_planes.ply").unlink()
        print(f"Deleted GT plane (was frame {rec.get('frame', '?')}), {len(self.saved)} remain")
        self._redraw_saved()
        # drop any now-stale extra geometry name at the end
        if self.widget.scene.has_geometry(f"gt{len(self.saved)}"):
            self.widget.scene.remove_geometry(f"gt{len(self.saved)}")
        self._set_status()

    def _on_key(self, e):
        if e.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        k = e.key
        P = self.plane
        if k == gui.KeyName.F:
            if len(self.sel) >= 2:
                self.plane = PlaneRect.fit(self.sel)
                self._redraw_plane()
            else:
                print("Pick at least 2 points (Ctrl+click) before F")
        elif k == gui.KeyName.S:
            self._save_current()
        elif k == gui.KeyName.C:
            self.sel = []
            self.plane = None
            self._redraw_sel()
            self._redraw_plane()
        elif k == gui.KeyName.X:
            self._delete_selected_gt()
        elif k == gui.KeyName.D:
            self._toggle_dynamic()
        elif k == gui.KeyName.Z:
            self._undo_last_pick()
        elif k == gui.KeyName.W:
            self._delete_last_plane()
        elif k == gui.KeyName.E:          # recorded-run overlay: off -> alive -> +evicted
            if self._load_run():
                self._run_mode = (self._run_mode + 1) % 3
                if self._run_mode == 0:
                    self._msg = "run overlay OFF"
                else:
                    tag = (f"[{self._run['src']}] ALIVE({len(self._run['alive'])})"
                           if self._run_mode == 1 else
                           f"[{self._run['src']}] ALIVE({len(self._run['alive'])})"
                           f"+EVICTED({len(self._run['evicted'])} red)")
                    self._msg = f"{tag}  {self._score_run()}  [{self._run['note']}]"
                    print(self._msg)
            else:
                self._msg = "no recorded run found (canonical_run_*/planes_run.json)"
            self._redraw_run()
            self._set_status()
        elif k == gui.KeyName.R:
            self._restore_deleted()
        elif k == gui.KeyName.COMMA:      # image pair only, back (stride 1 for fine audit)
            self.img_idx = max(0, self.img_idx - 1)
            self._update_images()
        elif k == gui.KeyName.PERIOD:     # image pair only, forward (stride 1)
            self.img_idx = min(len(self.frames) - 1, self.img_idx + 1)
            self._update_images()
        elif k == gui.KeyName.M:          # toggle bad-alignment mark on the IMG frame
            fid = self.frames[self.img_idx]["fid"]
            if fid in self.bad:
                self.bad.remove(fid)
                print(f"frame {fid:06d} unmarked")
            else:
                self.bad.add(fid)
                print(f"frame {fid:06d} marked BAD (inference will skip)")
            self._save_bad()
            self._set_status()
        elif k == gui.KeyName.LEFT:
            self.idx = max(0, self.idx - self.stride)
            self._load_frame()
        elif k == gui.KeyName.RIGHT:
            self.idx = min(len(self.frames) - 1, self.idx + self.stride)
            self._load_frame()
        elif P is not None and k == gui.KeyName.J:
            P.yaw -= np.radians(1.0); self._redraw_plane()
        elif P is not None and k == gui.KeyName.L:
            P.yaw += np.radians(1.0); self._redraw_plane()
        elif P is not None and k == gui.KeyName.I:
            n = P.normal(); P.cx += 0.02 * n[0]; P.cy += 0.02 * n[1]; self._redraw_plane()
        elif P is not None and k == gui.KeyName.K:
            n = P.normal(); P.cx -= 0.02 * n[0]; P.cy -= 0.02 * n[1]; self._redraw_plane()
        elif P is not None and k == gui.KeyName.U:
            P.width = max(0.1, P.width - 0.05); self._redraw_plane()
        elif P is not None and k == gui.KeyName.O:
            P.width += 0.05; self._redraw_plane()
        elif P is not None and k == gui.KeyName.T:
            P.z1 += 0.05; self._redraw_plane()
        elif P is not None and k == gui.KeyName.G:
            P.z1 = max(P.z0 + 0.05, P.z1 - 0.05); self._redraw_plane()
        elif P is not None and k == gui.KeyName.B:
            P.z0 = min(P.z1 - 0.05, P.z0 + 0.05); self._redraw_plane()
        elif P is not None and k == gui.KeyName.V:
            P.z0 -= 0.05; self._redraw_plane()
        elif k == gui.KeyName.Q:
            gui.Application.instance.quit()
        else:
            return gui.Widget.EventCallbackResult.IGNORED
        return gui.Widget.EventCallbackResult.HANDLED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/all/MonoGlass3D/monoglass_output")
    ap.add_argument("--stride", type=int, default=5, help="Frames to jump with arrow keys.")
    ap.add_argument("--voxel", type=float, default=0.0,
                    help="Optional voxel downsample of the displayed cloud (m). 0 = off.")
    ap.add_argument("--start-plane", type=int, default=-1,
                    help="Saved plane id to open on: jumps to its annotation frame, pre-selects "
                         "it (orange) and aims the camera at it.")
    ap.add_argument("--run", default="",
                    help="Recorded-run dir (canonical_run_*) or its planes_run.json for the E "
                         "overlay. Default: newest canonical_run_*/planes_run.json under --root.")
    args = ap.parse_args()

    app = App(Path(args.root), args.stride, args.voxel, start_plane=args.start_plane,
              run=args.run)
    print(f"{len(app.frames)} frames. GTs -> {app.gts_dir}/")
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
