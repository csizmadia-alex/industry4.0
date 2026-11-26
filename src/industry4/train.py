"""Train the edge classifier on the Kaggle casting set if present, else the synthetic impeller set.

Usage: python -m industry4.train [--n-train 2400] [--epochs 6]
Writes the checkpoint (models/*.pt) and results/classifier_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .config import abspath, load_config
from .model import build_model, preprocess, to_input
from pathlib import Path

from PIL import Image

from .synth import render


def make_split(seed0: int, n: int, size: int):
    xs, ys = [], []
    for i in range(n):
        nok = i % 2 == 1                       # balanced training set
        s = render(seed0 + i, nok)
        xs.append(preprocess(s.image, size))
        ys.append(int(nok))
    return torch.stack(xs), torch.tensor(ys)


def _real_files(base: Path):
    ok = sorted((base / "ok_front").glob("*.jp*g"))
    nok = sorted((base / "def_front").glob("*.jp*g"))
    return ok, nok


def load_real(root: Path, split: str, size: int):
    """Kaggle casting set: (tensor, labels) for one of its official splits (train | test)."""
    ok, nok = _real_files(root / "casting_data" / split)
    files = [(f, 0) for f in ok] + [(f, 1) for f in nok]
    xs = [preprocess(Image.open(f), size) for f, _ in files]
    return torch.stack(xs), torch.tensor([y for _, y in files])


def evaluate(model, x, y, bs=64):
    model.eval()
    probs = []
    with torch.inference_mode():
        for i in range(0, len(x), bs):
            probs.append(torch.softmax(model(to_input(x[i:i + bs])), 1)[:, 1])
    return torch.cat(probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data", choices=["auto", "real", "synthetic"], default="auto",
                    help="auto: Kaggle set if data/raw/casting_data/train exists, else synthetic")
    a = ap.parse_args()

    cfg = load_config()
    size = cfg.model.image_size
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(8)

    t0 = time.time()
    raw = abspath(cfg.paths.data_dir)
    real = a.data == "real" or (a.data == "auto" and (raw / "casting_data" / "train").exists())
    if real:
        # official train/test split; 15 % of train (random, seeded) held out for validation
        xall, yall = load_real(raw, "train", size)
        xte, yte = load_real(raw, "test", size)
        perm = torch.randperm(len(xall), generator=torch.Generator().manual_seed(a.seed))
        nva = int(0.15 * len(xall))
        xva, yva = xall[perm[:nva]], yall[perm[:nva]]
        xtr, ytr = xall[perm[nva:]], yall[perm[nva:]]
        a.n_train, a.n_test = len(xtr), len(xte)
    else:
        xtr, ytr = make_split(0, a.n_train, size)
        xva, yva = make_split(1_000_000, 400, size)
        xte, yte = make_split(2_000_000, a.n_test, size)
    print(f"data ready in {time.time()-t0:.0f}s", flush=True)

    model = build_model(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * ((len(xtr) + 31) // 32))
    lossf = nn.CrossEntropyLoss()
    history = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), 32):
            idx = perm[i:i + 32]
            xb, yb = xtr[idx], ytr[idx]
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[2])
            opt.zero_grad()
            loss = lossf(model(to_input(xb)), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        p = evaluate(model, xva, yva)
        acc = ((p >= 0.5).long() == yva).float().mean().item()
        history.append({"epoch": ep + 1, "train_loss": tot / len(xtr), "val_acc": acc})
        print(history[-1], f"t={time.time()-t0:.0f}s", flush=True)

    p = evaluate(model, xte, yte).numpy()
    y = yte.numpy()
    pred = p >= cfg.model.decision_threshold
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fnr = fn / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    prior = cfg.conveyor.defect_rate
    metrics = {
        "dataset": ("Kaggle casting product image data (ravirajsinh45), official train/test split, "
                    "15 % of train held out for validation" if real else
                    "synthetic (procedural impeller generator, see synth.py) - NOT real castings"),
        "n_val": len(yva),
        "n_train": a.n_train, "n_test": a.n_test, "epochs": a.epochs, "seed": a.seed,
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "accuracy": (tp + tn) / len(y), "fnr_miss_rate": fnr, "fpr_false_alarm_rate": fpr,
        "at_line_prior": {
            "defect_rate": prior,
            "expected_reject_rate": prior * (1 - fnr) + (1 - prior) * fpr,
            "precision": prior * (1 - fnr) / max(prior * (1 - fnr) + (1 - prior) * fpr, 1e-12),
        },
        "history": history, "train_seconds": time.time() - t0,
        "torch": torch.__version__,
    }
    ckpt = abspath(cfg.model.checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "version": ckpt.stem, "size": size}, ckpt)
    out = abspath(cfg.paths.results_dir) / "classifier_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("confusion", "accuracy", "fnr_miss_rate", "fpr_false_alarm_rate", "at_line_prior")}, indent=2))


if __name__ == "__main__":
    main()
