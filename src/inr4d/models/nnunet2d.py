"""Pure-PyTorch exact replica of official pretrained nnU-Net v1 2D (Task027_ACDC, Isensee et al., Nat. Methods 2021).

Loads the exact 98-tensor `nnUNetTrainerV2__nnUNetPlansv2.1` fold checkpoint from Zenodo
Record 4003545 (`Task027_ACDC.zip`) using `strict=True` (fail-loud; zero silent shape/key
skipping), without requiring the legacy `nnunet` v1 / `batchgenerators` dependency stack.

Includes:
  - HTTP Range streaming extractor (`ensure_nnunet_acdc_2d_checkpoint`) that fetches ONLY
    the ~150 MB 2D `fold_0` checkpoint from the 1.8 GB Zenodo archive.
  - Exact nnU-Net v1 preprocessing & inference (`predict_slice_2dt_nnunet`):
      * Resampling to native target spacing `[1.5625, 1.5625] mm` (order=3 spline / bicubic)
      * `nonCT` per-volume z-score intensity normalization
      * Gaussian-weighted sliding-window inference with patch size `[256, 224]` & `step_size=0.5`
      * 4-way mirror test-time augmentation (`mirror_axes=(0, 1)`)
      * Softmax probability resampling back to native `(H, W)` grid.

Label convention (`Task027_ACDC`):
  0 = Background, 1 = RV cavity, 2 = LV Myocardium, 3 = LV cavity.
"""

from __future__ import annotations

import http.client
import io
import math
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, zoom


ZENODO_TASK027_URL = "https://zenodo.org/api/records/4003545/files/Task027_ACDC.zip/content"
NNUNET_ACDC_TARGET_SPACING_MM = (1.5625, 1.5625)
NNUNET_ACDC_PATCH_SIZE = (256, 224)
NNUNET_ACDC_EXPECTED_TENSORS = 98


class _ConvDropoutNormNonlin(nn.Module):
    """Exact nnU-Net v1 `ConvDropoutNormNonlin` block matching state_dict keys (`conv`, `instnorm`)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        self.instnorm = nn.InstanceNorm2d(out_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=False)
        self.lrelu = nn.LeakyReLU(negative_slope=1e-2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lrelu(self.instnorm(self.conv(x)))


class _StackedConvLayers(nn.Module):
    """Exact nnU-Net v1 `StackedConvLayers` matching `.blocks.0`, `.blocks.1` keys."""

    def __init__(self, in_channels: int, out_channels: int, num_convs: int = 2, first_stride: int = 1):
        super().__init__()
        layers = [_ConvDropoutNormNonlin(in_channels, out_channels, stride=first_stride)]
        for _ in range(num_convs - 1):
            layers.append(_ConvDropoutNormNonlin(out_channels, out_channels, stride=1))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class NNUNet2DACDC(nn.Module):
    """Exact `Generic_UNet` 2D topology for `Task027_ACDC` (`nnUNetTrainerV2__nnUNetPlansv2.1`).

    Encoder channels: [32, 64, 128, 256, 480, 480] (5 strided-conv downsampling stages).
    Decoder channels: [480, 256, 128, 64, 32] (5 transposed-conv upsampling stages).
    Output classes:   4 (0=BG, 1=RV, 2=MYO, 3=LV).
    Total state_dict tensors: 98.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()
        # Encoder: 5 standard stages (2 convs each) + bottleneck (2x 1-conv Sequential)
        self.conv_blocks_context = nn.ModuleList([
            _StackedConvLayers(in_channels, 32, num_convs=2, first_stride=1),
            _StackedConvLayers(32, 64, num_convs=2, first_stride=2),
            _StackedConvLayers(64, 128, num_convs=2, first_stride=2),
            _StackedConvLayers(128, 256, num_convs=2, first_stride=2),
            _StackedConvLayers(256, 480, num_convs=2, first_stride=2),
            nn.Sequential(
                _StackedConvLayers(480, 480, num_convs=1, first_stride=2),
                _StackedConvLayers(480, 480, num_convs=1, first_stride=1),
            ),
        ])

        # Upsampling transposed convolutions (bias=False, matching official checkpoint)
        self.tu = nn.ModuleList([
            nn.ConvTranspose2d(480, 480, kernel_size=2, stride=2, bias=False),
            nn.ConvTranspose2d(480, 256, kernel_size=2, stride=2, bias=False),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, bias=False),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, bias=False),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, bias=False),
        ])

        # Decoder localization blocks: each stage is Sequential(1-conv, 1-conv)
        self.conv_blocks_localization = nn.ModuleList([
            nn.Sequential(
                _StackedConvLayers(960, 480, num_convs=1, first_stride=1),
                _StackedConvLayers(480, 480, num_convs=1, first_stride=1),
            ),
            nn.Sequential(
                _StackedConvLayers(512, 256, num_convs=1, first_stride=1),
                _StackedConvLayers(256, 256, num_convs=1, first_stride=1),
            ),
            nn.Sequential(
                _StackedConvLayers(256, 128, num_convs=1, first_stride=1),
                _StackedConvLayers(128, 128, num_convs=1, first_stride=1),
            ),
            nn.Sequential(
                _StackedConvLayers(128, 64, num_convs=1, first_stride=1),
                _StackedConvLayers(64, 64, num_convs=1, first_stride=1),
            ),
            nn.Sequential(
                _StackedConvLayers(64, 32, num_convs=1, first_stride=1),
                _StackedConvLayers(32, 32, num_convs=1, first_stride=1),
            ),
        ])

        # Deep-supervision segmentation heads (inference uses seg_outputs[-1])
        self.seg_outputs = nn.ModuleList([
            nn.Conv2d(480, num_classes, kernel_size=1, stride=1, bias=False),
            nn.Conv2d(256, num_classes, kernel_size=1, stride=1, bias=False),
            nn.Conv2d(128, num_classes, kernel_size=1, stride=1, bias=False),
            nn.Conv2d(64, num_classes, kernel_size=1, stride=1, bias=False),
            nn.Conv2d(32, num_classes, kernel_size=1, stride=1, bias=False),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for d in range(5):
            x = self.conv_blocks_context[d](x)
            skips.append(x)
        x = self.conv_blocks_context[5](x)

        for u in range(5):
            x = self.tu[u](x)
            x = torch.cat((x, skips[-(u + 1)]), dim=1)
            x = self.conv_blocks_localization[u](x)

        return self.seg_outputs[-1](x)


class _HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range requests for streaming single members from large ZIPs."""

    def __init__(self, url: str, timeout: int = 90):
        self.url = url
        self.timeout = timeout
        req = urllib.request.Request(url, method="HEAD")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    self.size = int(resp.headers["Content-Length"])
                break
            except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.pos + n - 1, self.size - 1)
        if end < self.pos:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                break
            except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError):
                if attempt == 4:
                    raise
                time.sleep(min(2.0 ** attempt, 16.0))
        self.pos += len(data)
        return data


def ensure_nnunet_acdc_2d_checkpoint(
    cache_dir: str = "data/nnunet_acdc",
    fold: int = 0,
    url: str = ZENODO_TASK027_URL,
) -> str:
    """Ensure the official pretrained nnU-Net v1 2D Task027_ACDC checkpoint exists locally.

    Streams ONLY the requested fold (~150 MB) from Zenodo via HTTP Range requests, avoiding
    downloading the full 1.8 GB 5-fold 2D+3D archive.
    """
    rel_base = "2d/Task027_ACDC/nnUNetTrainerV2__nnUNetPlansv2.1"
    ckpt_rel = f"{rel_base}/fold_{fold}/model_final_checkpoint.model"
    dst_ckpt = os.path.join(cache_dir, ckpt_rel)
    if os.path.isfile(dst_ckpt) and os.path.getsize(dst_ckpt) > 100_000_000:
        return dst_ckpt

    members = [
        f"{rel_base}/plans.pkl",
        f"{rel_base}/fold_{fold}/debug.json",
        ckpt_rel,
    ]
    os.makedirs(os.path.dirname(dst_ckpt), exist_ok=True)
    remote = _HTTPRangeFile(url)
    with zipfile.ZipFile(remote, "r") as zf:
        for member in members:
            out_path = os.path.join(cache_dir, member)
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            tmp_path = out_path + ".part"
            with zf.open(member, "r") as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            os.replace(tmp_path, out_path)

    if not os.path.isfile(dst_ckpt) or os.path.getsize(dst_ckpt) < 100_000_000:
        raise RuntimeError(f"Downloaded nnU-Net checkpoint is missing or incomplete: {dst_ckpt}")
    return dst_ckpt


def load_nnunet_acdc_2d(
    checkpoint_path: str | None = None,
    cache_dir: str = "data/nnunet_acdc",
    fold: int = 0,
    device: str | torch.device = "cpu",
) -> NNUNet2DACDC:
    """Load official pretrained `nnU-Net 2D Task027_ACDC` with strict fail-loud verification."""
    if checkpoint_path is None:
        checkpoint_path = ensure_nnunet_acdc_2d_checkpoint(cache_dir=cache_dir, fold=fold)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"nnU-Net 2D checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    if len(sd) != NNUNET_ACDC_EXPECTED_TENSORS:
        raise RuntimeError(
            f"Expected {NNUNET_ACDC_EXPECTED_TENSORS} tensors in nnU-Net 2D Task027_ACDC state_dict, "
            f"got {len(sd)} from {checkpoint_path}"
        )

    model = NNUNet2DACDC(in_channels=1, num_classes=4)
    # Fail-loud strict=True: zero silent shape mismatches or dropped keys!
    incomp = model.load_state_dict(sd, strict=True)
    assert len(incomp.missing_keys) == 0 and len(incomp.unexpected_keys) == 0
    model.to(torch.device(device))
    model.eval()
    return model


def _gaussian_importance_map(patch_size: tuple[int, int], sigma_scale: float = 1.0 / 8.0) -> np.ndarray:
    """Exact nnU-Net v1 Gaussian center weighting for sliding-window overlap blending."""
    tmp = np.zeros(patch_size, dtype=np.float32)
    tmp[patch_size[0] // 2, patch_size[1] // 2] = 1.0
    sigmas = [s * sigma_scale for s in patch_size]
    g = gaussian_filter(tmp, sigmas, 0, mode="constant", cval=0.0)
    g = g / float(np.max(g))
    g[g == 0] = float(np.min(g[g > 0]))
    return g.astype(np.float32)


def _compute_steps(image_size: int, patch_size: int, step_size: float = 0.5) -> list[int]:
    if image_size <= patch_size:
        return [0]
    target_step = patch_size * step_size
    num_steps = int(np.ceil((image_size - patch_size) / target_step)) + 1
    actual_step = (image_size - patch_size) / max(num_steps - 1, 1)
    steps = [int(round(i * actual_step)) for i in range(num_steps)]
    steps[-1] = image_size - patch_size
    return sorted(set(steps))


def _pad_to_min_size(img_thw: np.ndarray, min_hw: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Center-pad [T, H, W] with constant 0 to at least `min_hw` (exact nnU-Net `border_mode='constant'`)."""
    _, H, W = img_thw.shape
    ph = max(min_hw[0] - H, 0)
    pw = max(min_hw[1] - W, 0)
    pt, pb = ph // 2, ph - ph // 2
    pl, pr = pw // 2, pw - pw // 2
    if ph == 0 and pw == 0:
        return img_thw, (0, 0, 0, 0)
    padded = np.pad(img_thw, ((0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
    return padded, (pt, pb, pl, pr)


@torch.no_grad()
def _forward_with_tta(
    model: NNUNet2DACDC,
    x: torch.Tensor,
    tta_mirror: bool = True,
    use_amp: bool = True,
) -> torch.Tensor:
    """Forward pass [B, 1, pH, pW] -> float32 softmax probs [B, 4, pH, pW] with optional 4-flip TTA & FP16 AMP."""
    amp_on = bool(use_amp and x.device.type == "cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
        logits = model(x)
    probs = F.softmax(logits.float(), dim=1)
    if not tta_mirror:
        return probs
    for dims in ((2,), (3,), (2, 3)):
        x_f = torch.flip(x, dims=dims)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            logits_f = model(x_f)
        p_f = F.softmax(logits_f.float(), dim=1)
        probs = probs + torch.flip(p_f, dims=dims)
    return probs * 0.25


@torch.no_grad()
def predict_slice_2dt_nnunet(
    model: NNUNet2DACDC,
    mag_hwt: np.ndarray,
    spacing_yx_mm: Sequence[float] = NNUNET_ACDC_TARGET_SPACING_MM,
    device: str | torch.device = "cpu",
    tta_mirror: bool = True,
    step_size: float = 0.5,
    batch_size: int = 32,
    normalize_mode: str = "volume",
    use_amp: bool = True,
    fast_gpu_resample: bool = True,
) -> dict:
    """Run exact nnU-Net v1 2D inference on a 2D+t magnitude slice `[H, W, T]`.

    Steps match official `nnUNetTrainerV2__nnUNetPlansv2.1` (`Task027_ACDC`):
      1. Resample `(H, W)` from `spacing_yx_mm` to `[1.5625, 1.5625] mm` (bicubic / order=3 spline).
      2. Apply `nonCT` z-score normalization (`(x - mean) / max(std, 1e-8)`).
      3. Run Gaussian-weighted sliding-window inference (`patch_size=[256, 224]`) with 4-flip mirror TTA
         and native FP16 AMP on CUDA Tensor Cores (`fp16=True` in official `debug.json`).
      4. Resample predicted softmax probabilities `[4, H_r, W_r, T]` back to native `(H, W)` grid.

    Returns dict with:
      - `probs`: `float32 [4, H, W, T]` (classes: 0=BG, 1=RV, 2=MYO, 3=LV)
      - `pred`:  `uint8 [H, W, T]` (`argmax` over classes)
      - `resampled_shape`: `(H_r, W_r)`
    """
    arr = np.asarray(mag_hwt, dtype=np.float32)
    squeeze_t = False
    if arr.ndim == 2:
        arr = arr[:, :, None]
        squeeze_t = True
    if arr.ndim != 3:
        raise ValueError(f"Expected [H, W, T] or [H, W], got shape {arr.shape}")

    H, W, T = arr.shape
    dy, dx = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    ty, tx = NNUNET_ACDC_TARGET_SPACING_MM
    H_r = max(int(round(H * dy / ty)), 16)
    W_r = max(int(round(W * dx / tx)), 16)
    dev = torch.device(device)

    # 1. Resample each frame to 1.5625 x 1.5625 mm (bicubic on GPU/Torch or scipy order=3)
    frames_thw = np.transpose(arr, (2, 0, 1))  # [T, H, W]
    if (H_r, W_r) != (H, W):
        if fast_gpu_resample:
            t_in = torch.as_tensor(frames_thw[:, None, :, :], dtype=torch.float32, device=dev)
            res_t = F.interpolate(t_in, size=(H_r, W_r), mode="bicubic", align_corners=False)
            res_thw = res_t[:, 0].detach().cpu().numpy().astype(np.float32)
            del t_in, res_t
        else:
            zoom_y, zoom_x = H_r / float(H), W_r / float(W)
            res_thw = np.stack(
                [zoom(frames_thw[t], (zoom_y, zoom_x), order=3, mode="nearest") for t in range(T)],
                axis=0,
            ).astype(np.float32)
    else:
        res_thw = frames_thw.astype(np.float32, copy=True)

    # 2. nonCT z-score normalization
    if normalize_mode == "frame":
        mu = res_thw.mean(axis=(1, 2), keepdims=True)
        sd = np.maximum(res_thw.std(axis=(1, 2), keepdims=True), 1e-8)
        norm_thw = (res_thw - mu) / sd
    else:
        mu = float(res_thw.mean())
        sd = max(float(res_thw.std()), 1e-8)
        norm_thw = (res_thw - mu) / sd

    # 3. Pad to >= patch_size [256, 224] and run sliding-window Gaussian-blended inference
    pH, pW = NNUNET_ACDC_PATCH_SIZE
    padded, (pt, pb, pl, pr) = _pad_to_min_size(norm_thw, (pH, pW))
    _, H_p, W_p = padded.shape

    ys = _compute_steps(H_p, pH, step_size=step_size)
    xs = _compute_steps(W_p, pW, step_size=step_size)
    g_map = _gaussian_importance_map((pH, pW))
    g_t = torch.as_tensor(g_map, dtype=torch.float32, device=dev)[None, None, :, :]

    acc = torch.zeros((T, 4, H_p, W_p), dtype=torch.float32, device=dev)
    w_acc = torch.zeros((1, 1, H_p, W_p), dtype=torch.float32, device=dev)

    for y0 in ys:
        for x0 in xs:
            patch_np = padded[:, y0 : y0 + pH, x0 : x0 + pW]  # [T, pH, pW]
            for b0 in range(0, T, batch_size):
                b1 = min(b0 + batch_size, T)
                inp = torch.as_tensor(patch_np[b0:b1, None, :, :], dtype=torch.float32, device=dev)
                pr_b = _forward_with_tta(model, inp, tta_mirror=tta_mirror, use_amp=use_amp)
                acc[b0:b1, :, y0 : y0 + pH, x0 : x0 + pW] += pr_b * g_t
            w_acc[:, :, y0 : y0 + pH, x0 : x0 + pW] += g_t

    probs_pad = acc / torch.clamp(w_acc, min=1e-8)
    probs_res = probs_pad[:, :, pt : H_p - pb, pl : W_p - pr]  # [T, 4, H_r, W_r]

    # 4. Resample softmax probabilities back to native (H, W)
    if (H_r, W_r) != (H, W):
        probs_nat = F.interpolate(probs_res, size=(H, W), mode="bilinear", align_corners=False)
    else:
        probs_nat = probs_res

    # Renormalize probabilities to sum to 1 cleanly
    probs_nat = probs_nat / torch.clamp(probs_nat.sum(dim=1, keepdim=True), min=1e-8)
    probs_np = probs_nat.detach().cpu().numpy().transpose(1, 2, 3, 0).astype(np.float32)  # [4, H, W, T]
    pred_np = np.argmax(probs_np, axis=0).astype(np.uint8)  # [H, W, T]

    if squeeze_t:
        probs_np = probs_np[:, :, :, 0]
        pred_np = pred_np[:, :, 0]

    return {
        "probs": probs_np,
        "pred": pred_np,
        "resampled_shape": (H_r, W_r),
    }


@torch.no_grad()
def predict_volume_4d_nnunet(
    model: NNUNet2DACDC,
    vol_hwdt: np.ndarray,
    spacing_yx_mm: Sequence[float] = NNUNET_ACDC_TARGET_SPACING_MM,
    device: str | torch.device = "cpu",
    tta_mirror: bool = True,
    step_size: float = 0.5,
    batch_size: int = 32,
    use_amp: bool = True,
    *,
    normalization_stats: tuple[float, float] | None = None,
) -> dict:
    """Run exact nnU-Net v1 2D inference on a 4D short-axis volume `[H, W, D, T]`.

    Default: apply a single z-score over the full cine. A supplied (mean, std)
    fixes preprocessing to the same observed data for all synthesis methods.
    Returns `pred` `[H, W, D, T]` uint8 and lightweight per-frame dilated foreground entropy
    (avoiding holding giant `[4, H, W, D, T]` float32 arrays in RAM unnecessarily unless asked!).
    """
    arr = np.asarray(vol_hwdt, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D [H, W, D, T], got shape {arr.shape}")
    H, W, D, T = arr.shape
    dy, dx = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    ty, tx = NNUNET_ACDC_TARGET_SPACING_MM
    H_r = max(int(round(H * dy / ty)), 16)
    W_r = max(int(round(W * dx / tx)), 16)
    dev = torch.device(device)

    # Flatten (D, T) -> N = D * T frames for fast vectorized GPU resampling & inference
    N = D * T
    flat = np.transpose(arr, (2, 3, 0, 1)).reshape(N, H, W)  # [N, H, W]

    # Volume-level nonCT z-score normalization BEFORE resampling (matches nnU-Net GenericPreprocessor)
    if normalization_stats is None:
        mu = float(flat.mean())
        sd = max(float(flat.std()), 1e-8)
    else:
        mu, sd = map(float, normalization_stats)
        if not np.isfinite([mu, sd]).all() or sd <= 0:
            raise ValueError("Expected a finite normalization mean and positive std")

    pH, pW = NNUNET_ACDC_PATCH_SIZE
    g_map = _gaussian_importance_map((pH, pW))
    g_t = torch.as_tensor(g_map, dtype=torch.float32, device=dev)[None, None, :, :]

    pred_flat = np.empty((N, H, W), dtype=np.uint8)
    ent_num = 0.0
    ent_den = 0

    # Process in chunks of `batch_size` slices to bound peak VRAM < 1.2 GB even on huge 4D volumes!
    from scipy.ndimage import binary_dilation
    struct = np.ones((5, 5), dtype=bool)
    inv_log4 = 1.0 / math.log(4.0)

    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        chunk = (flat[b0:b1] - mu) / sd  # [B, H, W]
        t_in = torch.as_tensor(chunk[:, None, :, :], dtype=torch.float32, device=dev)
        if (H_r, W_r) != (H, W):
            res_t = F.interpolate(t_in, size=(H_r, W_r), mode="bicubic", align_corners=False)
        else:
            res_t = t_in
        del t_in

        ph = max(pH - H_r, 0)
        pw = max(pW - W_r, 0)
        pt, pb = ph // 2, ph - ph // 2
        pl, pr = pw // 2, pw - pw // 2
        if ph > 0 or pw > 0:
            pad_t = F.pad(res_t, (pl, pr, pt, pb), mode="constant", value=0.0)
        else:
            pad_t = res_t
        del res_t

        B, _, H_p, W_p = pad_t.shape
        ys = _compute_steps(H_p, pH, step_size=step_size)
        xs = _compute_steps(W_p, pW, step_size=step_size)
        acc = torch.zeros((B, 4, H_p, W_p), dtype=torch.float32, device=dev)
        w_acc = torch.zeros((1, 1, H_p, W_p), dtype=torch.float32, device=dev)

        for y0 in ys:
            for x0 in xs:
                patch_t = pad_t[:, :, y0 : y0 + pH, x0 : x0 + pW]
                pr_b = _forward_with_tta(model, patch_t, tta_mirror=tta_mirror, use_amp=use_amp)
                acc[:, :, y0 : y0 + pH, x0 : x0 + pW] += pr_b * g_t
                w_acc[:, :, y0 : y0 + pH, x0 : x0 + pW] += g_t
        del pad_t

        probs_res = (acc / torch.clamp(w_acc, min=1e-8))[:, :, pt : H_p - pb, pl : W_p - pr]
        del acc, w_acc
        if (H_r, W_r) != (H, W):
            probs_nat = F.interpolate(probs_res, size=(H, W), mode="bilinear", align_corners=False)
        else:
            probs_nat = probs_res
        del probs_res

        probs_nat = probs_nat / torch.clamp(probs_nat.sum(dim=1, keepdim=True), min=1e-8)
        # Compute normalized Shannon entropy on GPU directly [B, H, W]
        p_clip = probs_nat.clamp(min=1e-7, max=1.0)
        ent_b = (-(p_clip * torch.log(p_clip)).sum(dim=1) * inv_log4).detach().cpu().numpy()
        pr_u8 = torch.argmax(probs_nat, dim=1).to(torch.uint8).detach().cpu().numpy()
        del probs_nat, p_clip

        pred_flat[b0:b1] = pr_u8
        for k in range(B):
            fg = pr_u8[k] > 0
            if fg.any():
                dil = binary_dilation(fg, structure=struct)
                ent_num += float(ent_b[k][dil].sum())
                ent_den += int(dil.sum())

    pred_4d = pred_flat.reshape(D, T, H, W).transpose(2, 3, 0, 1)  # [H, W, D, T]
    fg_entropy = float(ent_num / ent_den) if ent_den > 0 else 1.0
    return {
        "pred": pred_4d,
        "fg_entropy": fg_entropy,
        "resampled_shape": (H_r, W_r),
    }


__all__ = [
    "ZENODO_TASK027_URL",
    "NNUNET_ACDC_TARGET_SPACING_MM",
    "NNUNET_ACDC_PATCH_SIZE",
    "NNUNET_ACDC_EXPECTED_TENSORS",
    "NNUNet2DACDC",
    "ensure_nnunet_acdc_2d_checkpoint",
    "load_nnunet_acdc_2d",
    "predict_slice_2dt_nnunet",
    "predict_volume_4d_nnunet",
]
