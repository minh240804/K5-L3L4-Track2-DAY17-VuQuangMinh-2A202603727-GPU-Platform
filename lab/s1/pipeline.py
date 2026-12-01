"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 128
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_NORM_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _norm_stats(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    if key not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=device, dtype=dtype).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (mean, std)
    return _NORM_CACHE[key]


def _preprocess_gpu(x: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.to(dtype=torch.float32).div_(255.0)
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                          align_corners=False, antialias=True)
        mean, std = _norm_stats(x.device, x.dtype)
        x = (x - mean).div_(std)
    return x.to(dtype=out_dtype) if x.dtype != out_dtype else x


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    pin = torch.cuda.is_available()
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=pin)


def infer_loader():
    pin = torch.cuda.is_available()
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_tensors = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            x = _preprocess_gpu(x, out_dtype=torch.float16 if use_amp else torch.float32)
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    return torch.stack(loss_tensors).float().cpu().tolist()


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.half()
    return model


@torch.no_grad()
def infer_step(model, x):
    out_dtype = torch.float16 if x.is_cuda else torch.float32
    x = _preprocess_gpu(x, out_dtype=out_dtype)
    return model(x)
