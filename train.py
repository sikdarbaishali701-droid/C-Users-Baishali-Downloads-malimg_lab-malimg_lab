"""Training / evaluation harness.

Example:
  python train.py --data data/malimg --model malcnn --img-size 64 --epochs 30 --seeds 0 1 2
Model selection uses validation macro-F1; the TEST split is touched once per seed.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import make_loaders
from models import build_model, count_params
from splits import prepare_splits


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="root/<family>/<image or binary>")
    p.add_argument("--raw", action="store_true", help="data folder holds raw binaries (converted on the fly)")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--model", default="malcnn"); p.add_argument("--width", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.3); p.add_argument("--pretrained", action="store_true")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=8, help="early stop on val macro-F1 (0=off)")
    p.add_argument("--class-weights", action="store_true", help="inverse-frequency loss weights")
    p.add_argument("--balanced-sampler", action="store_true")
    p.add_argument("--augment", action="store_true", help="random +-4px shifts")
    p.add_argument("--dedup", choices=["none", "exact", "near"], default="near")
    p.add_argument("--hamming", type=int, default=4)
    p.add_argument("--val-frac", type=float, default=0.1); p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--max-bytes", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def pick_device(s):
    if s != "auto":
        return torch.device(s)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    tot, n, preds, tgts = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        tot += criterion(out, y).item() * len(y); n += len(y)
        preds.append(out.argmax(1).cpu()); tgts.append(y.cpu())
    t, p = torch.cat(tgts).numpy(), torch.cat(preds).numpy()
    return {"loss": tot / n, "acc": accuracy_score(t, p),
            "macro_f1": f1_score(t, p, average="macro", zero_division=0)}, t, p


def run_seed(args, seed, device):
    out = Path(args.out) / f"seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    sd = prepare_splits(args.data, seed, args.dedup, args.hamming, args.val_frac, args.test_frac,
                        args.raw, out / "splits.json", Path(args.out) / "dhash_cache.json", args.max_bytes)
    db = make_loaders(sd, args.img_size, args.batch_size, args.augment, args.balanced_sampler,
                      args.workers, args.max_bytes, Path(args.out) / "cache", seed)
    C = len(db.classes)
    print(f"[seed {seed}] {len(sd.paths)} samples, {C} classes, {len(set(sd.groups.tolist()))} groups | "
          + " ".join(f"{k}={len(v)}" for k, v in sd.idx.items()))

    model = build_model(args.model, C, in_ch=1, width=args.width, dropout=args.dropout,
                        pretrained=args.pretrained).to(device)
    crit = nn.CrossEntropyLoss(weight=db.class_weights.to(device) if args.class_weights else None,
                               label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl, n = 0.0, 0
        for x, y in db.loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y); loss.backward(); opt.step()
            tl += loss.item() * len(y); n += len(y)
        sched.step()
        vm, _, _ = evaluate(model, db.loaders["val"], device, crit)
        hist.append({"epoch": ep, "train_loss": tl / n, **{f"val_{k}": v for k, v in vm.items()}})
        print(f"  ep {ep:3d} train_loss {tl/n:.4f} | val loss {vm['loss']:.4f} acc {vm['acc']:.4f} f1 {vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best:
            best, bad, best_state = vm["macro_f1"], 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print("  early stop"); break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "classes": db.classes, "args": vars(args),
                "mean": db.mean, "std": db.std}, out / "best.pt")
    tm, t, p = evaluate(model, db.loaders["test"], device, crit)
    cm = confusion_matrix(t, p, labels=list(range(C))); np.save(out / "confusion.npy", cm)
    rep = classification_report(t, p, labels=list(range(C)), target_names=db.classes, zero_division=0, digits=4)
    (out / "test_report.txt").write_text(rep)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8)); ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(C)); ax.set_yticks(range(C))
        ax.set_xticklabels(db.classes, rotation=90, fontsize=6); ax.set_yticklabels(db.classes, fontsize=6)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # optional dependency
        print("  (no confusion png:", e, ")")
    res = {"seed": seed, "best_val_macro_f1": best, "test_acc": tm["acc"], "test_macro_f1": tm["macro_f1"],
           "params": count_params(model), "train_seconds": time.time() - t0, "epochs_run": len(hist)}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(f"[seed {seed}] TEST acc {tm['acc']:.4f} macro-F1 {tm['macro_f1']:.4f}")
    return res


def main(argv=None):
    args = get_args(argv)
    device = pick_device(args.device); print("device:", device)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    results = [run_seed(args, s, device) for s in args.seeds]
    summ = {m: {"mean": float(np.mean([r[m] for r in results])), "std": float(np.std([r[m] for r in results]))}
            for m in ("test_acc", "test_macro_f1")}
    (Path(args.out) / "summary.json").write_text(json.dumps({"runs": results, "summary": summ}, indent=1))
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
