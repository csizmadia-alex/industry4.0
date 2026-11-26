#!/usr/bin/env python
"""Train/test leakage audit of the Kaggle casting dataset + re-evaluation of the shipped model.

    python scripts/check_dataset_leakage.py        # -> results/dataset_leakage.json

1. exact duplicates   : byte-identical files (MD5) present in both `train` and `test`
2. near duplicates    : Pearson correlation of 32x32 grayscale thumbnails >= NEAR_CORR (0.999). The threshold is
                        calibrated: the dataset is very homogeneous (same part, camera, light), so the nearest-neighbour
                        correlation of an ordinary image is already ~0.98; only the >= 0.999 tail is separable. The same
                        statistic is computed train -> other-train as the baseline rate of "look-alikes" inside the data.
3. re-evaluation      : the shipped checkpoint on (a) the whole test split, (b) test without exact duplicates,
                        (c) test without exact AND near duplicates, with Wilson 95 % intervals.

The official `test` split is what the report's classifier numbers come from; this script quantifies how much of it
the model could have memorised.
"""
from __future__ import annotations

import hashlib
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from PIL import Image

from industry4.config import ROOT, abspath, load_config
from industry4.model import Classifier

NEAR_CORR = 0.999
THUMB = 32


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def thumb(path: Path) -> np.ndarray:
    """Zero-mean, unit-norm 32x32 grayscale thumbnail (dot product = Pearson correlation)."""
    a = np.asarray(Image.open(path).convert("L").resize((THUMB, THUMB), Image.LANCZOS), dtype=np.float32).flatten()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-9)


def main() -> None:
    cfg = load_config()
    base = abspath(cfg.paths.data_dir) / "casting_data"
    if not base.exists():
        sys.exit(f"dataset not found at {base} (see data/README.md)")

    def files(split):
        return sorted(p for p in (base / split).glob("*/*") if p.suffix.lower() in (".jpeg", ".jpg", ".png"))

    tr, te = files("train"), files("test")
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()   # noqa: E731
    tr_md5 = {}
    for p in tr:
        tr_md5.setdefault(md5(p), []).append(p)
    A = np.stack([thumb(p) for p in tr])
    B = np.stack([thumb(p) for p in te])
    best = (B @ A.T).max(1)
    # baseline: how often does a *train* image have a >= NEAR_CORR look-alike among the other train images?
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tr), size=min(1000, len(tr)), replace=False)
    S = A[idx] @ A.T
    S[np.arange(len(idx)), idx] = -1
    base_rate = float((S.max(1) >= NEAR_CORR).mean())

    rows = []
    for p, c in zip(te, best):
        y = 1 if p.parent.name == "def_front" else 0
        rows.append({"path": str(p.relative_to(base)), "y": y, "exact": md5(p) in tr_md5,
                     "near": bool(c >= NEAR_CORR), "max_corr_to_train": round(float(c), 5)})

    clf = Classifier(abspath(cfg.model.checkpoint_path), cfg.model.image_size, 4)
    for r in rows:
        r["pred"] = int(clf.predict(Image.open(base / r["path"]))[0] >= cfg.model.decision_threshold)

    def stats(sel):
        tp = sum(1 for r in sel if r["y"] and r["pred"]); fn = sum(1 for r in sel if r["y"] and not r["pred"])
        fp = sum(1 for r in sel if not r["y"] and r["pred"]); tn = sum(1 for r in sel if not r["y"] and not r["pred"])
        return {"n": len(sel), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "accuracy": round((tp + tn) / max(len(sel), 1), 4),
                "fn_rate": round(fn / max(tp + fn, 1), 4), "fn_rate_ci95": wilson(fn, tp + fn),
                "fp_rate": round(fp / max(fp + tn, 1), 4), "fp_rate_ci95": wilson(fp, fp + tn)}

    out = {
        "dataset": str(base.relative_to(ROOT)), "n_train": len(tr), "n_test": len(te), "near_corr_threshold": NEAR_CORR, "thumbnail_px": THUMB,
        "baseline_train_to_other_train_lookalike_rate": round(base_rate, 4),
        "test_median_max_corr_to_train": round(float(np.median(best)), 4),
        "train_files_with_an_exact_twin_inside_train": sum(len(v) - 1 for v in tr_md5.values()),
        "test_exact_duplicates_of_train": sum(r["exact"] for r in rows),
        "test_exact_duplicates_by_class": {"ok_front": sum(r["exact"] for r in rows if not r["y"]),
                                           "def_front": sum(r["exact"] for r in rows if r["y"])},
        "test_near_or_exact_duplicates_of_train": sum(r["exact"] or r["near"] for r in rows),
        "test_near_duplicates_by_class": {"ok_front": sum((r["exact"] or r["near"]) for r in rows if not r["y"]),
                                          "def_front": sum((r["exact"] or r["near"]) for r in rows if r["y"])},
        "eval_all_test": stats(rows),
        "eval_without_exact_duplicates": stats([r for r in rows if not r["exact"]]),
        "eval_without_exact_or_near_duplicates": stats([r for r in rows if not (r["exact"] or r["near"])]),
        "note": "Near duplicates are an approximation (thumbnail correlation >= %.3f). 'rows' lists duplicates and misclassified files." % NEAR_CORR,
        "rows": [{k: v for k, v in r.items() if k != "pred"} | {"correct": r["pred"] == r["y"]} for r in rows
                 if r["exact"] or r["near"] or r["pred"] != r["y"]],
    }
    dst = ROOT / "results" / "dataset_leakage.json"
    dst.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
