"""SurfaceGuard AI - model definition and inference.

Architecture copied from the Kaggle notebook (Experiment 3):
EfficientNet-B0 + ResNet34 U-Net style SurfaceNet ensemble,
with TTA and per-class calibrated thresholds.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800

TTA_MODES = {
    "original": [None],
    "horizontal": [None, (3,)],
    "fourway": [None, (3,), (2,), (2, 3)],
}


# ---------------------------------------------------------------- model
class CBR(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(CBR(in_ch + skip_ch, out_ch), CBR(out_ch, out_ch))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class Encoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "resnet34":
            self.net = torchvision.models.resnet34(weights=None)
            self.channels = (64, 64, 128, 256, 512)
        elif name == "efficientnet_b0":
            self.net = torchvision.models.efficientnet_b0(weights=None)
            self.feature_indices = (0, 2, 3, 5, 7)
            self.channels = (32, 24, 40, 112, 320)
        else:
            raise ValueError(name)

    def forward(self, x):
        if self.name == "resnet34":
            n = self.net
            x0 = n.relu(n.bn1(n.conv1(x)))
            x1 = n.layer1(n.maxpool(x0))
            x2 = n.layer2(x1)
            x3 = n.layer3(x2)
            x4 = n.layer4(x3)
            return x0, x1, x2, x3, x4
        feats = {}
        for i, layer in enumerate(self.net.features):
            x = layer(x)
            if i in self.feature_indices:
                feats[i] = x
        return tuple(feats[i] for i in self.feature_indices)


class SurfaceNet(nn.Module):
    def __init__(self, encoder_name):
        super().__init__()
        self.encoder_name = encoder_name
        self.enc = Encoder(encoder_name)
        c0, c1, c2, c3, c4 = self.enc.channels
        self.up4 = DecoderBlock(c4, c3, 256)
        self.up3 = DecoderBlock(256, c2, 128)
        self.up2 = DecoderBlock(128, c1, 64)
        self.up1 = DecoderBlock(64, c0, 32)
        self.seg_head = nn.Sequential(CBR(32, 32), nn.Conv2d(32, 4, kernel_size=1))
        self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(c4 * 2, 4))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        x = (x - self.mean) / self.std
        x0, x1, x2, x3, x4 = self.enc(x)
        pooled = torch.cat([x4.mean(dim=(2, 3)), x4.amax(dim=(2, 3))], dim=1)
        cls = self.cls_head(pooled)
        d = self.up4(x4, x3)
        d = self.up3(d, x2)
        d = self.up2(d, x1)
        d = self.up1(d, x0)
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return self.seg_head(d), cls


# ---------------------------------------------------------------- loading
def _state_dict(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}


def load_models(model_dir):
    model_dir = Path(model_dir)
    eff = SurfaceNet("efficientnet_b0")
    eff.load_state_dict(_state_dict(model_dir / "efficientnet_b0_best.pth"), strict=True)
    res = SurfaceNet("resnet34")
    res.load_state_dict(_state_dict(model_dir / "resnet34_best.pth"), strict=True)
    calib = torch.load(model_dir / "experiment3_calibration.pth", map_location="cpu", weights_only=False)
    return eff.eval(), res.eval(), calib


# ---------------------------------------------------------------- inference
def preprocess(rgb):
    """rgb: HxWx3 uint8 -> (1,3,128,800) float tensor in 0..1"""
    import cv2

    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0, rgb


@torch.inference_mode()
def _tta(model, x, mode):
    seg_sum = cls_sum = 0
    dims_list = TTA_MODES[mode]
    for dims in dims_list:
        xi = x if dims is None else torch.flip(x, dims=dims)
        seg, cls = model(xi)
        seg, cls = torch.sigmoid(seg), torch.sigmoid(cls)
        if dims is not None:
            seg = torch.flip(seg, dims=dims)
        seg_sum = seg_sum + seg
        cls_sum = cls_sum + cls
    return seg_sum / len(dims_list), cls_sum / len(dims_list)


def predict(eff, res, calib, x):
    """Returns masks (4,H,W) bool, pixel probs (4,H,W), class probs (4,)"""
    mode = calib["selected_tta"]
    w = float(calib["selected_weight"])
    p1, c1 = _tta(eff, x, mode)
    p2, c2 = _tta(res, x, mode)
    probs = (w * p1 + (1 - w) * p2)[0].numpy()
    cls_probs = (w * c1 + (1 - w) * c2)[0].numpy()

    masks = np.zeros((4, H, W), dtype=bool)
    for k in range(4):
        thr, min_area, cls_thr = calib["best_params"][k]
        m = probs[k] >= thr
        if cls_probs[k] < cls_thr or m.sum() < min_area:
            m[:] = False
        masks[k] = m
    return masks, probs, cls_probs


def mask_to_rle(mask):
    """Column-major RLE, 1-indexed (same as the competition format)."""
    pixels = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    pixels = np.pad(pixels, (1, 1))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))
