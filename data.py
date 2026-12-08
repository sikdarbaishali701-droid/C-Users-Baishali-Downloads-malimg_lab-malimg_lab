"""Unified PyTorch data loading: pre-rendered images and raw binaries -> same tensors."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from bytes2img import load_any, resize_gray
from splits import SplitData


def build_image_cache(paths, img_size, max_bytes=None, cache_dir=None) -> np.ndarray:
    """(N, S, S) uint8 array of every sample, optionally memoised on disk."""
    f = None
    if cache_dir:
        key = hashlib.sha1(("|".join(map(str, paths)) + f"|{img_size}|{max_bytes}").encode()).hexdigest()[:16]
        f = Path(cache_dir) / f"images_{img_size}_{key}.npy"
        if f.exists():
            return np.load(f)
    arr = np.stack([resize_gray(load_any(p, max_bytes=max_bytes), img_size) for p in paths])
    if f:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, arr)
    return arr


def _random_shift(x, pad):
    _, h, w = x.shape
    x = F.pad(x, (pad,) * 4)
    i, j = np.random.randint(0, 2 * pad + 1, size=2)
    return x[:, i:i + h, j:j + w]


class MalwareImageDataset(Dataset):
    def __init__(self, images, labels, indices, mean, std, augment=False, shift=4):
        self.images, self.labels, self.indices = images, labels, np.asarray(indices)
        self.mean, self.std, self.augment, self.shift = mean, std, augment, shift

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = self.images[j].float().div_(255.0).unsqueeze(0)  # (1,S,S) in [0,1]
        if self.augment and self.shift > 0:
            x = _random_shift(x, self.shift)
        return (x - self.mean) / self.std, int(self.labels[j])


@dataclass
class DataBundle:
    loaders: dict
    classes: list
    class_counts: np.ndarray      # train-set counts per class
    class_weights: torch.Tensor   # inverse-frequency, mean 1 (for CrossEntropyLoss)
    mean: float
    std: float


def make_loaders(sd: SplitData, img_size=64, batch_size=64, augment=False, balanced_sampler=False,
                 num_workers=0, max_bytes=None, cache_dir=None, seed=0) -> DataBundle:
    images = torch.from_numpy(build_image_cache(sd.paths, img_size, max_bytes, cache_dir))
    labels = torch.from_numpy(sd.labels).long()
    tr = sd.idx["train"]
    train_pix = images[tr].float().div(255.0)
    mean, std = float(train_pix.mean()), float(train_pix.std().clamp_min(1e-6))  # train-only stats

    C = len(sd.classes)
    counts = np.bincount(sd.labels[tr], minlength=C)
    w = counts.sum() / (C * np.maximum(counts, 1))
    class_weights = torch.tensor(w / w.mean(), dtype=torch.float32)

    g = torch.Generator().manual_seed(seed)
    mk = lambda name, aug: MalwareImageDataset(images, labels, sd.idx[name], mean, std, aug)
    train_ds = mk("train", augment)
    sampler = None
    if balanced_sampler:
        sw = torch.tensor(1.0 / np.maximum(counts, 1))[labels[tr]]
        sampler = WeightedRandomSampler(sw, num_samples=len(tr), replacement=True, generator=g)
    common = dict(batch_size=batch_size, num_workers=num_workers)
    loaders = {
        "train": DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, generator=g,
                            drop_last=len(train_ds) > batch_size, **common),
        "val": DataLoader(mk("val", False), shuffle=False, **common),
        "test": DataLoader(mk("test", False), shuffle=False, **common),
    }
    return DataBundle(loaders, sd.classes, counts, class_weights, mean, std)
