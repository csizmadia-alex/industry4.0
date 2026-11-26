"""MobileNetV3-small classifier (OK / NOK) with optional Grad-CAM explanation."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        m = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:  # no network -> random init, said loudly
        print(f"[model] pretrained weights unavailable ({exc}); random init")
        m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m


def preprocess(img: Image.Image, size: int) -> torch.Tensor:
    g = img.convert("L").resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)
    return t.unsqueeze(0)  # (1,H,W), still 1 channel


def to_input(batch_1ch: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) in [0,1] -> normalised (B,3,H,W)."""
    x = batch_1ch.expand(-1, 3, -1, -1)
    return (x - MEAN) / STD


class Classifier:
    def __init__(self, checkpoint: str | Path, size: int = 224, threads: int = 2):
        torch.set_num_threads(threads)
        self.size = size
        self.model = build_model(pretrained=False)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.version = ckpt.get("version", "unknown")
        self._cam = None

    @torch.inference_mode()
    def predict(self, img: Image.Image) -> tuple[float, float]:
        """Returns (p_nok, inference_ms)."""
        t0 = time.perf_counter()
        x = to_input(preprocess(img, self.size).unsqueeze(0))
        p = torch.softmax(self.model(x), dim=1)[0, 1].item()
        return p, (time.perf_counter() - t0) * 1000.0

    def explain(self, img: Image.Image) -> tuple[Image.Image, float]:
        """Grad-CAM overlay for the NOK class. Returns (RGB image, ms)."""
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        t0 = time.perf_counter()
        if self._cam is None:
            self._cam = GradCAM(model=self.model, target_layers=[self.model.features[-1]])
        x = to_input(preprocess(img, self.size).unsqueeze(0))
        with torch.enable_grad():
            cam = self._cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
        base = np.asarray(img.convert("RGB").resize((self.size, self.size)), dtype=np.float32) / 255.0
        overlay = show_cam_on_image(base, cam, use_rgb=True)
        return Image.fromarray(overlay), (time.perf_counter() - t0) * 1000.0
