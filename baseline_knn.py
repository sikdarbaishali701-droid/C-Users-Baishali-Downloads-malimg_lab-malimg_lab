"""Cheap non-deep baseline on the SAME splits: downsampled pixels + k-NN (paper used GIST + k-NN, k=3)."""
import argparse
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from bytes2img import load_any, resize_gray
from splits import prepare_splits


def run(data, seed=0, dedup="near", hamming=4, size=32, k=3, raw=False):
    sd = prepare_splits(data, seed, dedup, hamming, raw=raw)
    X = np.stack([resize_gray(load_any(p), size).ravel() for p in sd.paths]).astype(np.float32) / 255.0
    y = sd.labels
    knn = KNeighborsClassifier(k).fit(X[sd.idx["train"]], y[sd.idx["train"]])
    pred = knn.predict(X[sd.idx["test"]]); t = y[sd.idx["test"]]
    return accuracy_score(t, pred), f1_score(t, pred, average="macro", zero_division=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedup", default="near"); ap.add_argument("--hamming", type=int, default=4)
    ap.add_argument("--size", type=int, default=32); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    acc, f1 = run(a.data, a.seed, a.dedup, a.hamming, a.size, a.k, a.raw)
    print(f"kNN(k={a.k}) test acc {acc:.4f} macro-F1 {f1:.4f}")
