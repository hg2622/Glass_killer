"""Minimal PLY I/O for Glass Killer (ascii writer + ascii/binary reader)."""
from typing import List, Optional, Tuple

import numpy as np


def write_ply_xyzrgb_ascii(path: str, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    if xyz.shape[0] != rgb_u8.shape[0]:
        raise ValueError("xyz and rgb must have same number of points")
    n = int(xyz.shape[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb_u8):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def load_ply_xyzrgb(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read PLY vertex xyz (+ optional rgb). Supports ascii and binary_little_endian."""
    type_map = {
        "char": np.int8,
        "uchar": np.uint8,
        "int8": np.int8,
        "uint8": np.uint8,
        "short": np.int16,
        "ushort": np.uint16,
        "int16": np.int16,
        "uint16": np.uint16,
        "int": np.int32,
        "uint": np.uint32,
        "int32": np.int32,
        "uint32": np.uint32,
        "float": np.float32,
        "float32": np.float32,
        "double": np.float64,
        "float64": np.float64,
    }

    with open(path, "rb") as f:
        if f.readline().decode("ascii", errors="strict").strip() != "ply":
            raise ValueError(f"{path}: not a PLY file")

        fmt = ""
        vertex_count = 0
        in_vertex = False
        props: List[Tuple[str, str]] = []

        while True:
            line_raw = f.readline()
            if not line_raw:
                raise ValueError(f"{path}: unexpected EOF in header")
            line = line_raw.decode("ascii", errors="strict").strip()
            if line.startswith("format "):
                parts = line.split()
                fmt = parts[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = (len(parts) >= 3 and parts[1] == "vertex")
                if in_vertex:
                    vertex_count = int(parts[2])
                    props = []
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if len(parts) >= 3 and parts[1] != "list":
                    props.append((parts[2], parts[1]))
            elif line == "end_header":
                break

        names = [n for n, _ in props]
        if "x" not in names or "y" not in names or "z" not in names:
            raise ValueError(f"{path}: vertex props missing x/y/z")

        if fmt == "ascii":
            rows: List[List[float]] = []
            ncols = len(props)
            for _ in range(vertex_count):
                s = f.readline().decode("ascii", errors="ignore").strip()
                if not s:
                    continue
                vals = s.split()
                if len(vals) < ncols:
                    continue
                rows.append([float(vals[i]) for i in range(ncols)])
            if len(rows) == 0:
                return np.zeros((0, 3), np.float32), None
            arr = np.asarray(rows, dtype=np.float32)
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            xyz = arr[:, [ix, iy, iz]].astype(np.float32)
            rgb = None
            if all(c in names for c in ("red", "green", "blue")):
                ir, ig, ib = names.index("red"), names.index("green"), names.index("blue")
                rgb = np.clip(arr[:, [ir, ig, ib]], 0, 255).astype(np.uint8)
            return xyz, rgb

        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: unsupported format {fmt}")

        dt = np.dtype([(n, type_map[t]) for n, t in props])
        data = np.fromfile(f, dtype=dt, count=vertex_count)
        if data.size == 0:
            return np.zeros((0, 3), np.float32), None

        xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
        rgb = None
        if all(c in data.dtype.names for c in ("red", "green", "blue")):
            rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
        return xyz, rgb
