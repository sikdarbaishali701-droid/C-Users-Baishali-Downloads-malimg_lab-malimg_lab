"""Dataset scanning + leakage-aware train/val/test splitting (no torch needed).

Malimg contains many near-identical images inside a family; a plain random split
puts siblings in both train and test and inflates accuracy. We hash every image
(dHash), merge near-duplicates (per class) into groups, and split BY GROUP.
  dedup="none"  -> ordinary stratified random split (paper-style, may leak)
  dedup="exact" -> groups = identical dHash
  dedup="near"  -> groups = dHash Hamming distance <= `hamming`
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from bytes2img import IMG_EXTS, RESAMPLE, load_any

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class SplitData:
    paths: list
    labels: np.ndarray
    classes: list
    groups: np.ndarray
    idx: dict  # "train"/"val"/"test" -> np.ndarray of indices into paths


def scan_folder(root, raw: bool = False):
    """root/<family>/<files>. raw=True also accepts non-image files (raw binaries)."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise FileNotFoundError(f"no class sub-folders in {root}")
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).rglob("*")):
            if p.is_file() and not p.name.startswith(".") and (raw or p.suffix.lower() in IMG_EXTS):
                paths.append(p)
                labels.append(ci)
    return paths, np.array(labels), classes


def dhash(arr: np.ndarray, hash_size: int = 8) -> int:
    im = Image.fromarray(arr).resize((hash_size + 1, hash_size), RESAMPLE)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def compute_hashes(paths, root, cache_path=None, max_bytes=None):
    cache = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text())
    changed = False
    for p in paths:
        k = str(Path(p).relative_to(root))
        if k not in cache:
            cache[k] = format(dhash(load_any(p, max_bytes=max_bytes)), "016x")
            changed = True
    if cache_path and changed:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache))
    return [int(cache[str(Path(p).relative_to(root))], 16) for p in paths]


def build_groups(hashes, labels, max_hamming: int = 0) -> np.ndarray:
    """Group ids; duplicates are only merged within the same class."""
    h = np.array(hashes, dtype=np.uint64)
    groups = np.zeros(len(h), dtype=np.int64)
    offset = 0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        hc = h[idx]
        m = len(hc)
        rows, cols = [], []
        for s in range(0, m, 256):
            x = hc[s:s + 256, None] ^ hc[None, :]
            d = _POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1, dtype=np.uint16)
            r, cc = np.nonzero(d <= max_hamming)
            rows.append(r + s); cols.append(cc)
        r, cc = np.concatenate(rows), np.concatenate(cols)
        g = coo_matrix((np.ones(len(r), dtype=np.int8), (r, cc)), shape=(m, m))
        n_comp, comp = connected_components(g, directed=False)
        groups[idx] = comp + offset
        offset += n_comp
    return groups


def make_splits(labels, groups, val_frac=0.1, test_frac=0.2, seed=0) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold
    n = len(labels)
    X = np.zeros((n, 1))
    k_test = max(2, round(1 / test_frac))
    tv, test = next(StratifiedGroupKFold(k_test, shuffle=True, random_state=seed).split(X, labels, groups))
    k_val = max(2, round((1 - test_frac) / val_frac))
    tr, va = next(StratifiedGroupKFold(k_val, shuffle=True, random_state=seed + 1)
                  .split(X[tv], labels[tv], groups[tv]))
    return {"train": tv[tr], "val": tv[va], "test": test}


def save_splits(path, root, data: SplitData, meta: dict):
    rel = lambda ids: [str(Path(data.paths[i]).relative_to(root)) for i in ids]
    out = {"meta": meta, "classes": data.classes, **{k: rel(v) for k, v in data.idx.items()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))


def load_splits(path, root, paths) -> dict:
    d = json.loads(Path(path).read_text())
    lookup = {str(Path(p).relative_to(root)): i for i, p in enumerate(paths)}
    return {k: np.array([lookup[r] for r in d[k]]) for k in ("train", "val", "test")}


def prepare_splits(root, seed=0, dedup="near", hamming=4, val_frac=0.1, test_frac=0.2,
                   raw=False, split_file=None, hash_cache=None, max_bytes=None) -> SplitData:
    root = Path(root)
    paths, labels, classes = scan_folder(root, raw)
    if dedup == "none":
        groups = np.arange(len(paths))
    else:
        hashes = compute_hashes(paths, root, hash_cache, max_bytes)
        groups = build_groups(hashes, labels, 0 if dedup == "exact" else hamming)
    if split_file and Path(split_file).exists():
        idx = load_splits(split_file, root, paths)
    else:
        idx = make_splits(labels, groups, val_frac, test_frac, seed)
    data = SplitData(paths, labels, classes, groups, idx)
    if split_file and not Path(split_file).exists():
        save_splits(split_file, root, data, dict(seed=seed, dedup=dedup, hamming=hamming))
    return data
