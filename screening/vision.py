"""CPU convolutional classifiers with pure-NumPy runtime inference (PyTorch optional for training)."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - production inference uses pure NumPy
    torch = None
    nn = None

ROOT = Path(__file__).resolve().parent
CONFIG = {
    "xray": ("pneumoniamnist", "8f4eceb4ccffa70c672198ea285246c6", 1),
    "skin": ("dermamnist", "b70a2f5635c6199aeaa28c31d7202e1f", 3),
}


if nn is not None:
    class Net(nn.Module):
        def __init__(self, channels):
            super().__init__()
            layers = []
            for width, stride in [(16, 2), (24, 2), (40, 2), (48, 1)]:
                layers.extend([
                    nn.Conv2d(channels, width, 3, stride, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ])
                channels = width
            self.encoder = nn.Sequential(*layers)
            self.head = nn.Conv2d(48, 1, 1)

        def forward(self, x):
            return self.head(self.encoder(x)).mean((1, 2, 3))


def tensor(x):
    if x.ndim == 3:
        x = x[..., None]
    arr = np.transpose(x.copy(), (0, 3, 1, 2)).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr) if torch is not None else arr


def _fold_bn(arrays, conv_key, bn_key=None):
    w = arrays[f"{conv_key}.weight"].astype(np.float32)
    if bn_key is not None:
        a = arrays[f"{bn_key}.weight"].astype(np.float32) / np.sqrt(
            arrays[f"{bn_key}.running_var"].astype(np.float32) + 1e-5
        )
        b = arrays[f"{bn_key}.bias"].astype(np.float32) - a * arrays[f"{bn_key}.running_mean"].astype(np.float32)
        w = w * a[:, None, None, None]
    else:
        b = arrays[f"{conv_key}.bias"].astype(np.float32)
    return w, b


def _conv2d_np(x, w, b, stride=1, relu=True):
    k = w.shape[2]
    if k == 1:
        out = np.tensordot(w[:, :, 0, 0], x, axes=([1], [0])) + b[:, None, None]
    else:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        patches = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::stride, ::stride, :, :]
        out = np.einsum("ocmn,chwmn->ohw", w, patches, optimize=True) + b[:, None, None]
    if relu:
        np.maximum(out, 0.0, out=out)
    return out


@lru_cache(maxsize=2)
def load(kind):
    encoder_layers = []
    with np.load(ROOT / f"{kind}-weights.npz", allow_pickle=False) as arrays:
        for idx, stride in ((0, 2), (3, 2), (6, 2), (9, 1)):
            w, b = _fold_bn(arrays, f"encoder.{idx}", f"encoder.{idx + 1}")
            encoder_layers.append((w, b, stride))
        head_w, head_b = _fold_bn(arrays, "head")
    return (encoder_layers, head_w, head_b), json.loads((ROOT / f"{kind}-v1.json").read_text())


def classify(kind, image):
    (encoder_layers, head_w, head_b), card = load(kind)
    x = np.transpose(image.astype(np.float32), (2, 0, 1)) / 127.5 - 1.0
    for w, b, stride in encoder_layers:
        x = _conv2d_np(x, w, b, stride=stride, relu=True)
    # Class activation map relative to head bias
    cam = np.tensordot(head_w[:, :, 0, 0], x, axes=([1], [0]))[0]
    bias = float(head_b[0])
    logit = float(cam.mean()) + bias
    score = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
    threshold = card["threshold"]
    unsure = abs(score - threshold) <= 0.08
    return dict(
        status="uncertain" if unsure else "research",
        score=score,
        threshold=threshold,
        message="Near the experimental cutoff. Seek clinical review."
        if unsure
        else "Research only. This cannot establish or exclude disease.",
        activation=cam.tolist(),
        bias=bias,
    )


class ImageTask:
    FIELDS = {"pixels", "modality"}

    def __init__(self, kind, title, modality, examples):
        self.kind, self.TITLE, self.modality, self.examples = kind, title, modality, examples
        self.ARTIFACT = ROOT / f"{kind}-v1.json"

    def predict(self, values):
        def reject(message):
            return dict(status="unsupported", message=message + " No score.")

        if values.get("modality") != self.modality:
            return reject("Confirm the correct image type.")
        pixels = values.get("pixels")
        n = CONFIG[self.kind][2]
        if (
            type(pixels) != list
            or len(pixels) != 4096 * n
            or any(type(v) != int or not 0 <= v <= 255 for v in pixels)
        ):
            return reject("Expected 64 × 64 pixels in the specified format.")
        image = np.asarray(pixels, dtype=np.uint8).reshape(64, 64, n)
        if image.mean(axis=2).std() < 4:
            return reject("Insufficient image contrast.")
        if n == 3 and np.ptp(image, axis=2).mean() < 3:
            return reject("Color dermoscopy is required.")
        return classify(self.kind, image)


xray = ImageTask(
    "xray",
    "Pediatric chest X-ray",
    "pediatric frontal chest radiograph",
    {0: "Normal", 1: "Pneumonia"},
)
skin = ImageTask(
    "skin",
    "Skin lesion classification",
    "color dermoscopy",
    {5: "Melanocytic nevus", 4: "Melanoma", 1: "Basal cell carcinoma"},
)
