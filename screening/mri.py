"""2-D FLAIR slice research model with pure-NumPy runtime inference (PyTorch optional for training)."""
import json
from functools import lru_cache
import numpy as np
from fetch_mri import DATA

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - production inference uses pure NumPy
    torch = None
    nn = None
    F = None

ROOT = DATA.parent
ARTIFACT = ROOT / "mri-v1.json"
TITLE = "Brain MRI · FLAIR segmentation"
FIELDS = {"pixels", "modality"}
SIZE = 80


if nn is not None:
    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
        )

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down1 = block(1, 8)
            self.down2 = block(8, 16)
            self.deep = block(16, 32)
            self.up2 = block(48, 16)
            self.up1 = block(24, 8)
            self.out = nn.Conv2d(8, 1, 1)

        def forward(self, x):
            a = self.down1(x)
            b = self.down2(F.max_pool2d(a, 2))
            c = self.deep(F.max_pool2d(b, 2))
            d = self.up2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
            return self.out(self.up1(torch.cat([F.interpolate(d, scale_factor=2), a], 1)))[:, 0]


def eligible(images):
    return (images.std((1, 2)) >= 3) & (np.percentile(images, 99, axis=(1, 2)) >= 8)


def normalize_np(images):
    x = images.astype("float32")
    denom = np.maximum(np.percentile(x, 99, axis=(1, 2), keepdims=True), 1)
    return np.clip(x / denom, 0, 2)[:, None]


def normalize(images):
    arr = normalize_np(images)
    return torch.tensor(arr, dtype=torch.float32) if torch is not None else arr


def detection_score(p):
    return np.partition(p.reshape(len(p), -1), -16, axis=1)[:, -16:].mean(1)


def _fold_bn(data, conv_prefix, bn_prefix=None):
    w = data[f"{conv_prefix}.weight"].astype(np.float32)
    if bn_prefix is not None:
        a = data[f"{bn_prefix}.weight"].astype(np.float32) / np.sqrt(
            data[f"{bn_prefix}.running_var"].astype(np.float32) + 1e-5
        )
        b = data[f"{bn_prefix}.bias"].astype(np.float32) - a * data[f"{bn_prefix}.running_mean"].astype(np.float32)
        w = w * a[:, None, None, None]
    else:
        b = data[f"{conv_prefix}.bias"].astype(np.float32)
    return w, b


def _conv2d_np(x, w, b, relu=True):
    # x: (C_in, H, W), w: (C_out, C_in, k, k)
    k = w.shape[2]
    if k == 1:
        out = np.tensordot(w[:, :, 0, 0], x, axes=([1], [0])) + b[:, None, None]
    else:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        patches = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))
        out = np.einsum("ocmn,chwmn->ohw", w, patches, optimize=True) + b[:, None, None]
    if relu:
        np.maximum(out, 0.0, out=out)
    return out


def _maxpool2(x):
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def _upsample2(x):
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


@lru_cache(maxsize=1)
def load():
    layers = {}
    with np.load(ROOT / "mri-weights.npz", allow_pickle=False) as data:
        for stage in ("down1", "down2", "deep", "up2", "up1"):
            layers[stage] = (
                _fold_bn(data, f"{stage}.0", f"{stage}.1"),
                _fold_bn(data, f"{stage}.3", f"{stage}.4"),
            )
        layers["out"] = _fold_bn(data, "out")
    return layers, json.loads(ARTIFACT.read_text())


def _run_block(x, pair):
    (w1, b1), (w2, b2) = pair
    return _conv2d_np(_conv2d_np(x, w1, b1, relu=True), w2, b2, relu=True)


def _forward_np(x_chw, layers):
    a = _run_block(x_chw, layers["down1"])
    b = _run_block(_maxpool2(a), layers["down2"])
    c = _run_block(_maxpool2(b), layers["deep"])
    d = _run_block(np.concatenate([_upsample2(c), b], axis=0), layers["up2"])
    e = _run_block(np.concatenate([_upsample2(d), a], axis=0), layers["up1"])
    w_out, b_out = layers["out"]
    logits = _conv2d_np(e, w_out, b_out, relu=False)[0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def predict(values):
    raw = values.get("pixels")
    if (
        values.get("modality") != "axial-flair"
        or type(raw) != list
        or len(raw) != SIZE ** 2
        or any(type(n) != int or not 0 <= n <= 255 for n in raw)
    ):
        return dict(status="unsupported", message="Expected an 80 × 80 grayscale axial FLAIR slice.")
    x = np.array(raw).reshape(1, SIZE, SIZE)
    if not eligible(x)[0]:
        return dict(status="unsupported", message="Insufficient contrast. No mask produced.")
    layers, card = load()
    p = _forward_np(normalize_np(x)[0], layers)[None, :, :]
    mask = p[0] >= card["pixel_threshold"]
    score = float(detection_score(p)[0])
    cut = card["threshold"]
    uncertain = abs(score - cut) < 0.08 or (score >= cut) != bool(mask.any())
    return dict(
        status="uncertain" if uncertain else "research",
        score=score,
        threshold=cut,
        mask=mask.astype(int).ravel().tolist(),
        area=int(mask.sum()),
        message="Uncertain slice. Seek specialist review."
        if uncertain
        else "A slice score cannot establish tumor presence, grade or absence.",
    )
