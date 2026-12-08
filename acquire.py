"""Dataset acquisition helpers. Target layout everywhere else: DATA/<family>/<image>.png

  python acquire.py kaggle --slug afagarap/malimg-dataset --dest data/raw_download
  python acquire.py url https://.../malimg.zip --dest data/raw_download [--sha256 HEX]
  python acquire.py merge data/raw_download/<dir-with-train-val> data/malimg   # flatten train/val/test/<family>
  python acquire.py verify data/malimg
  python acquire.py build  my_binaries/ data/mydata                            # raw binaries -> PNGs (bytes2img)

NOTE: Malimg is distributed as IMAGES only. Hosting/layout of mirrors changes, so always run `verify`.
Handle real malware only in an isolated VM; this toolkit only reads bytes and never executes anything.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from bytes2img import IMG_EXTS, convert_dir


def cmd_kaggle(a):
    if shutil.which("kaggle") is None:
        sys.exit("kaggle CLI not found: pip install kaggle, then put your API token in ~/.kaggle/kaggle.json")
    Path(a.dest).mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", a.slug, "-p", a.dest, "--unzip"], check=True)
    print("downloaded ->", a.dest, "\nnext: run `verify` (and `merge` if it has train/val/test folders)")


def cmd_url(a):
    Path(a.dest).mkdir(parents=True, exist_ok=True)
    fn = Path(a.dest) / Path(a.url.split("?")[0]).name
    urllib.request.urlretrieve(a.url, fn)
    if a.sha256:
        h = hashlib.sha256(fn.read_bytes()).hexdigest()
        if h != a.sha256.lower():
            sys.exit(f"sha256 mismatch: {h}")
    try:
        shutil.unpack_archive(fn, a.dest)
    except shutil.ReadError:
        print("not an archive; left as-is:", fn)
    print("downloaded ->", a.dest)


def cmd_merge(a):
    src, dst = Path(a.src), Path(a.dst)
    n = 0
    for part in ("train", "val", "valid", "validation", "test"):
        for fam in sorted((src / part).glob("*")) if (src / part).is_dir() else []:
            if not fam.is_dir():
                continue
            (dst / fam.name).mkdir(parents=True, exist_ok=True)
            for f in fam.iterdir():
                if f.suffix.lower() in IMG_EXTS:
                    shutil.copy2(f, dst / fam.name / f"{part}_{f.name}"); n += 1
    print(f"merged {n} images -> {dst}")


def cmd_verify(a):
    root = Path(a.root)
    top = [d.name for d in root.iterdir() if d.is_dir()] if root.exists() else sys.exit("no such folder")
    if any(t.lower() in {"train", "val", "valid", "validation", "test"} for t in top):
        print("WARNING: top-level folders look like pre-made splits:", top, "-> run `merge` first")
    if list(root.glob("*.npz")) or list(root.glob("*.npy")):
        print("NOTE: found .npz/.npy arrays; this toolkit expects folders of images (convert arrays to PNGs first)")
    counts, widths, bad = Counter(), Counter(), 0
    for fam in sorted(d for d in root.iterdir() if d.is_dir()):
        for f in fam.rglob("*"):
            if f.suffix.lower() in IMG_EXTS:
                try:
                    with Image.open(f) as im:
                        widths[im.size[0]] += 1
                    counts[fam.name] += 1
                except Exception:
                    bad += 1
    tot = sum(counts.values())
    print(f"{len(counts)} classes, {tot} images, {bad} unreadable (paper: 25 classes, 9,458; mirrors often 9,339)")
    for k, v in counts.most_common():
        print(f"  {k:<22}{v:>6}  ({100*v/max(tot,1):.1f}%)")
    print("widths:", dict(sorted(widths.items())))
    if counts:
        print(f"imbalance ratio (max/min): {max(counts.values())/min(counts.values()):.1f}")


def cmd_build(a):
    print(f"converted {convert_dir(a.src, a.dst)} binaries -> {a.dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("kaggle"); k.add_argument("--slug", default="afagarap/malimg-dataset"); k.add_argument("--dest", default="data/raw_download"); k.set_defaults(f=cmd_kaggle)
    u = sp.add_parser("url"); u.add_argument("url"); u.add_argument("--dest", default="data/raw_download"); u.add_argument("--sha256"); u.set_defaults(f=cmd_url)
    m = sp.add_parser("merge"); m.add_argument("src"); m.add_argument("dst"); m.set_defaults(f=cmd_merge)
    v = sp.add_parser("verify"); v.add_argument("root"); v.set_defaults(f=cmd_verify)
    b = sp.add_parser("build"); b.add_argument("src"); b.add_argument("dst"); b.set_defaults(f=cmd_build)
    a = ap.parse_args(); a.f(a)
