"""Byte-to-image conversion (Nataraj et al., VizSec 2011, Sec. 3).

A binary is read as a vector of uint8 and reshaped to a 2-D array whose width
depends on file size (paper Table 1) and whose height varies. The file is only
READ as bytes -- it is never executed or parsed.

CLI:  python bytes2img.py SRC_DIR DST_DIR [--width N] [--max-bytes N]
      SRC_DIR layout: SRC_DIR/<family>/<any files>  ->  DST_DIR/<family>/<file>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
RESAMPLE = Image.Resampling.BILINEAR  # PIL antialiases when downscaling

# Paper Table 1: (exclusive upper bound in bytes, image width). kB taken as 1024 B.
_WIDTH_TABLE = [
    (10 * 1024, 32), (30 * 1024, 64), (60 * 1024, 128), (100 * 1024, 256),
    (200 * 1024, 384), (500 * 1024, 512), (1000 * 1024, 768),
]


def width_for_size(n_bytes: int) -> int:
    for limit, width in _WIDTH_TABLE:
        if n_bytes < limit:
            return width
    return 1024


def bytes_to_array(buf: np.ndarray | bytes, width: int | None = None) -> np.ndarray:
    """uint8 vector -> (H, W) uint8 array; last row zero-padded (black)."""
    buf = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray)) else buf
    if buf.size == 0:
        raise ValueError("empty input")
    width = width or width_for_size(buf.size)
    rows = -(-buf.size // width)  # ceil
    out = np.zeros(rows * width, dtype=np.uint8)
    out[: buf.size] = buf
    return out.reshape(rows, width)


def file_to_array(path, width: int | None = None, max_bytes: int | None = None) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8, count=max_bytes if max_bytes else -1)
    return bytes_to_array(buf, width)


def load_any(path, width: int | None = None, max_bytes: int | None = None) -> np.ndarray:
    """Unified entry point: pre-rendered image files are loaded as grayscale,
    anything else is treated as a raw binary and converted on the fly."""
    path = Path(path)
    if path.suffix.lower() in IMG_EXTS:
        with Image.open(path) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)
    return file_to_array(path, width, max_bytes)


def resize_gray(arr: np.ndarray, size: int) -> np.ndarray:
    """(H, W) uint8 -> (size, size) uint8. NOTE: distorts aspect ratio (tall images)."""
    return np.asarray(Image.fromarray(arr).resize((size, size), RESAMPLE), dtype=np.uint8)


def convert_dir(src: Path, dst: Path, width=None, max_bytes=None) -> int:
    n = 0
    for fam in sorted(d for d in Path(src).iterdir() if d.is_dir() and not d.name.startswith(".")):
        (Path(dst) / fam.name).mkdir(parents=True, exist_ok=True)
        for f in sorted(p for p in fam.rglob("*") if p.is_file() and not p.name.startswith(".")):
            try:
                arr = file_to_array(f, width, max_bytes)
            except ValueError:
                print(f"skip empty: {f}")
                continue
            Image.fromarray(arr, "L").save(Path(dst) / fam.name / (f.name + ".png"))  # lossless
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--width", type=int, default=None, help="fixed width (default: paper Table 1)")
    ap.add_argument("--max-bytes", type=int, default=None, help="only read the first N bytes")
    a = ap.parse_args()
    print(f"converted {convert_dir(a.src, a.dst, a.width, a.max_bytes)} files -> {a.dst}")
