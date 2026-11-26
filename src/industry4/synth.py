"""Camera-signal sources: procedural impeller images (synthetic) or the real Kaggle set.

The reported results use the real Kaggle casting images (:class:`RealSource`, ``conveyor.source: real``).
:class:`SyntheticSource` is a procedural fallback (300x300 grayscale pump-impeller top views with four defect
families: blow hole, pinhole cluster, shrinkage crack, burr) for running the pipeline without the dataset. Accuracy
measured on it says NOTHING about real castings; the pub/sub, timing and state-interpretation behaviour does not
depend on it. Select it explicitly with ``conveyor.source: synthetic`` (``auto`` falls back to it silently).
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = 300
DEFECT_TYPES = ("blowhole", "pinhole", "shrinkage", "burr")


@dataclass
class Sample:
    image: Image.Image          # PIL, mode L (grayscale) or RGB
    truth: str                  # "OK" | "NOK"
    defect_type: str | None     # only for synthetic NOK


def _base_impeller(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    cx = SIZE / 2 + rng.uniform(-4, 4)
    cy = SIZE / 2 + rng.uniform(-4, 4)
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx) + rng.uniform(0, 2 * np.pi)

    R = rng.uniform(128, 140)
    img = np.full((SIZE, SIZE), rng.uniform(18, 34), np.float32)       # dark background
    disc = r < R
    # radial metallic shading + concentric rings
    shade = 120 + 40 * (1 - r / R) + 10 * np.sin(r / rng.uniform(6, 10))
    # vanes: angular modulation
    vanes = rng.integers(5, 9)
    shade = shade + 22 * np.sin(vanes * th + 0.05 * r)
    img[disc] = shade[disc]
    # hub hole and rim
    img[r < rng.uniform(22, 30)] = rng.uniform(25, 45)
    rim = (r > R - 8) & disc
    img[rim] += 25
    # global lighting gradient
    ang = rng.uniform(0, 2 * np.pi)
    img += (np.cos(ang) * dx + np.sin(ang) * dy) * rng.uniform(0.0, 0.12)
    img *= rng.uniform(0.85, 1.15)
    # surface grain
    grain = rng.normal(0, rng.uniform(4, 9), img.shape).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 1.2)
    img += grain * disc
    return img, (cx, cy, R)


def _add_defect(img: np.ndarray, geom, kind: str, rng: np.random.Generator) -> np.ndarray:
    cx, cy, R = geom
    layer = np.zeros_like(img)

    def point_on_disc(rmin=40, rmax=None):
        rmax = rmax or R - 12
        rr = rng.uniform(rmin, rmax)
        a = rng.uniform(0, 2 * np.pi)
        return int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a))

    sev = rng.uniform(0.55, 1.0)       # severity: some defects are subtle
    if kind == "blowhole":
        for _ in range(rng.integers(1, 4)):
            x, y = point_on_disc()
            axes = (int(rng.uniform(4, 12)), int(rng.uniform(4, 12)))
            cv2.ellipse(layer, (x, y), axes, rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.5)
        img = img * (1 - sev * 0.85 * layer) + (img.mean() * 0.15) * layer * sev
    elif kind == "pinhole":
        x0, y0 = point_on_disc()
        for _ in range(rng.integers(6, 20)):
            x = int(x0 + rng.normal(0, 9))
            y = int(y0 + rng.normal(0, 9))
            cv2.circle(layer, (x, y), int(rng.integers(1, 3)), 1.0, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.8)
        img = img * (1 - sev * 0.9 * layer)
    elif kind == "shrinkage":
        x, y = point_on_disc()
        pts = [(x, y)]
        a = rng.uniform(0, 2 * np.pi)
        for _ in range(rng.integers(4, 9)):
            a += rng.normal(0, 0.7)
            step = rng.uniform(6, 14)
            x += step * np.cos(a)
            y += step * np.sin(a)
            pts.append((int(x), int(y)))
        cv2.polylines(layer, [np.array(pts, np.int32)], False, 1.0, int(rng.integers(2, 4)), cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
        img = img * (1 - sev * 0.8 * layer)
    elif kind == "burr":
        a = rng.uniform(0, 2 * np.pi)
        width = rng.uniform(0.15, 0.4)
        n = 24
        pts = []
        for i in range(n + 1):
            ang = a + width * (i / n - 0.5) * 2
            bump = rng.uniform(5, 16) * np.sin(np.pi * i / n) ** 0.7
            pts.append((int(cx + (R + bump) * np.cos(ang)), int(cy + (R + bump) * np.sin(ang))))
        for i in range(n, -1, -1):
            ang = a + width * (i / n - 0.5) * 2
            pts.append((int(cx + (R - 2) * np.cos(ang)), int(cy + (R - 2) * np.sin(ang))))
        cv2.fillPoly(layer, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
        img = img * (1 - layer) + (130 + 20 * sev) * layer
    return img


def render(seed: int, nok: bool, kind: str | None = None) -> Sample:
    rng = np.random.default_rng(seed)
    img, geom = _base_impeller(rng)
    dtype = None
    if nok:
        dtype = kind or DEFECT_TYPES[int(rng.integers(0, len(DEFECT_TYPES)))]
        img = _add_defect(img, geom, dtype, rng)
    img += rng.normal(0, rng.uniform(1.5, 4.0), img.shape)     # sensor noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    return Sample(Image.fromarray(img, "L"), "NOK" if nok else "OK", dtype)


def to_jpeg(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.convert("L").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def from_jpeg(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


class SyntheticSource:
    """Endless stream; defect_rate is adjustable at run time (fault injection)."""

    name = "synthetic"

    def __init__(self, seed: int = 42, defect_rate: float = 0.02):
        self.rng = random.Random(seed)
        self.seed = seed
        self.defect_rate = defect_rate
        self.n = 0

    def next(self) -> Sample:
        nok = self.rng.random() < self.defect_rate
        s = render(self.seed * 1_000_003 + self.n, nok)
        self.n += 1
        return s


class RealSource:
    """Kaggle casting dataset: draws OK/NOK files with the configured defect rate."""

    name = "real"

    def __init__(self, root: Path, split: str = "test", seed: int = 42, defect_rate: float = 0.02):
        base = root / "casting_data" / split
        self.ok = sorted((base / "ok_front").glob("*.jpeg")) + sorted((base / "ok_front").glob("*.jpg"))
        self.nok = sorted((base / "def_front").glob("*.jpeg")) + sorted((base / "def_front").glob("*.jpg"))
        if not self.ok or not self.nok:
            raise FileNotFoundError(base)
        self.rng = random.Random(seed)
        self.defect_rate = defect_rate

    def next(self) -> Sample:
        nok = self.rng.random() < self.defect_rate
        p = self.rng.choice(self.nok if nok else self.ok)
        return Sample(Image.open(p).convert("L"), "NOK" if nok else "OK", None)


def make_source(cfg, root: Path):
    mode = cfg.conveyor.source
    real_dir = root / "casting_data"
    if mode in ("auto", "real") and real_dir.exists():
        return RealSource(root, "test", cfg.conveyor.seed, cfg.conveyor.defect_rate)
    if mode == "real":
        raise FileNotFoundError(f"{real_dir} not found: conveyor.source=real needs the Kaggle dataset (see data/README.md); "
                                "set conveyor.source=synthetic to use the procedural images instead")
    return SyntheticSource(cfg.conveyor.seed, cfg.conveyor.defect_rate)
