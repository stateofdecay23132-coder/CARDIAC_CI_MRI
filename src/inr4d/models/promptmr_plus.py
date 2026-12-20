"""Official PromptMR+ (CMRxRecon 2024 #1) wrapper and 2D+t zero-shot reconstructor.

Uses the official `hellopipu/PromptMR-plus` `PromptMR` class and the official HuggingFace
CMRxRecon 2024 cardiac checkpoint loaded with `strict=True` (fail loud on any mismatch).
"""

from __future__ import annotations

import copy
import importlib
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch


PROMPTMR_PLUS_REPO_URL = "https://github.com/hellopipu/PromptMR-plus.git"
PROMPTMR_PLUS_CKPT_URL = (
    "https://huggingface.co/hellopipu/PromptMR/resolve/main/"
    "weights/cmr24-cardiac/promptmr-plus-epoch=11-step=337764.ckpt"
)

CMR24_PROMPTMR_PLUS_CFG = dict(
    num_cascades=12,
    num_adj_slices=5,
    n_feat0=48,
    feature_dim=[72, 96, 120],
    prompt_dim=[24, 48, 72],
    sens_n_feat0=24,
    sens_feature_dim=[36, 48, 60],
    sens_prompt_dim=[12, 24, 36],
    len_prompt=[5, 5, 5],
    prompt_size=[64, 32, 16],
    n_enc_cab=[2, 3, 3],
    n_dec_cab=[2, 2, 3],
    n_skip_cab=[1, 1, 1],
    n_bottleneck_cab=3,
    no_use_ca=False,
    learnable_prompt=False,
    adaptive_input=True,
    n_buffer=4,
    n_history=11,
    use_sens_adj=True,
)


def ensure_promptmr_plus_assets(cache_dir: str) -> tuple[str, str]:
    """Ensure official PromptMR-plus repo and CMRxRecon24 checkpoint exist locally."""
    os.makedirs(cache_dir, exist_ok=True)
    repo_dir = os.path.join(cache_dir, "PromptMR-plus")
    if not os.path.isfile(os.path.join(repo_dir, "models", "promptmr.py")):
        subprocess.run(
            ["git", "clone", "--depth", "1", PROMPTMR_PLUS_REPO_URL, repo_dir],
            check=True,
        )

    ckpt_path = os.path.join(cache_dir, "promptmr-plus-cmr24.ckpt")
    if not (os.path.isfile(ckpt_path) and os.path.getsize(ckpt_path) > 300_000_000):
        tmp_path = ckpt_path + ".tmp"
        urllib.request.urlretrieve(PROMPTMR_PLUS_CKPT_URL, tmp_path)
        if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) <= 300_000_000:
            raise RuntimeError(
                f"Downloaded PromptMR+ checkpoint is missing or too small: {tmp_path}"
            )
        os.replace(tmp_path, ckpt_path)
    return repo_dir, ckpt_path


def _extract_promptmr_state_dict(state_dict: dict) -> dict:
    if any(k.startswith("promptmr.") for k in state_dict):
        clean_sd = {}
        for k, v in state_dict.items():
            if k.startswith("promptmr."):
                clean_sd[k[len("promptmr."):]] = v
            elif not k.startswith("loss."):
                raise RuntimeError(f"Unexpected non-promptmr key in checkpoint: {k}")
        return clean_sd
    return dict(state_dict)


def load_promptmr_plus_cmr24(
    cache_dir: str,
    device: str | torch.device = "cuda",
) -> torch.nn.Module:
    """Load official PromptMR+ CMRxRecon24 model with strict=True (fail loud)."""
    repo_dir, ckpt_path = ensure_promptmr_plus_assets(cache_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {}) or {}
    model_version = str(hparams.get("model_version", "promptmr_v2"))
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    mod = importlib.import_module(f"models.{model_version}")
    PromptMR = getattr(mod, "PromptMR")

    cfg = dict(CMR24_PROMPTMR_PLUS_CFG)
    for key in list(cfg.keys()):
        if key in hparams:
            cfg[key] = hparams[key]
    model = PromptMR(**cfg)
    for blk in getattr(model, "cascades", []):
        if not hasattr(blk, "n_buffer") and hasattr(blk, "model") and hasattr(blk.model, "n_buffer"):
            blk.n_buffer = blk.model.n_buffer
    state_dict = ckpt["state_dict"] if ("state_dict" in ckpt) else ckpt
    clean_sd = _extract_promptmr_state_dict(state_dict)
    assert len(clean_sd) > 100, f"Unexpected PromptMR+ state_dict size: {len(clean_sd)}"
    model.load_state_dict(clean_sd, strict=True)
    print(
        f"[PromptMR+] Loaded model_version={model_version} | cascades={cfg['num_cascades']} "
        f"| params={sum(p.numel() for p in model.parameters())/1e6:.1f}M",
        flush=True,
    )
    model.to(torch.device(device))
    model.eval()
    return model


def measure_contiguous_acs_lines(mask_ky_t: np.ndarray) -> int:
    """Largest fully acquired interval placed as in PromptMR KspaceACSExtractor."""
    arr = np.asarray(mask_ky_t, dtype=bool)
    if arr.ndim != 2 or not arr.shape[1]:
        raise ValueError("Expected a [Ky, T] mask with at least one frame")
    common = arr.all(axis=1)
    ky = len(common)
    # The intervals are nested, including for even widths and odd Ky.
    for width in range(1, ky + 1):
        start = (ky - width + 1) // 2
        if not common[start:start + width].all():
            return width - 1
    return ky


def window_acs_widths(mask: np.ndarray, periodic: bool) -> list[int]:
    """An ACS line must be complete across readout and all five input frames."""
    complete = np.asarray(mask, dtype=bool).all(axis=1)
    return [measure_contiguous_acs_lines(complete[:, _window(t, complete.shape[1], periodic)])
            for t in range(complete.shape[1])]


def _window(t: int, total: int, periodic: bool) -> list[int]:
    return [i % total if periodic else min(max(i, 0), total - 1)
            for i in range(t - 2, t + 3)]


class _FixedSensitivity(torch.nn.Module):
    """External Walsh ablation only. One [C, Ky, Kx] map shared by five frames."""

    def __init__(self, smaps, device):
        super().__init__()
        maps = torch.as_tensor(smaps, dtype=torch.complex64, device=device)
        norm = torch.linalg.vector_norm(maps, dim=0)
        if not torch.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("Invalid external coil sensitivity norm")
        maps = (maps / norm).transpose(1, 2).repeat(5, 1, 1)[None]
        self.register_buffer("maps", torch.view_as_real(maps).contiguous())

    def forward(self, *args, **kwargs):
        return self.maps


def reconstruct_2dt_promptmr_plus(
    model: torch.nn.Module,
    k_under: np.ndarray,
    mask: np.ndarray,
    device: str | torch.device = "cuda",
    compute_sens_per_coil: bool = True,
    periodic: bool = True,
    external_smaps: np.ndarray | None = None,
) -> dict:
    """Run zero-shot PromptMR+ on `[C, Ky, Kx, T]` complex k-space and `[Ky, Kx, T]` mask.

    Axis orientation invariant: input phase-encode is axis 1 (`Ky`) and readout is axis 2
    (`Kx`); PromptMR+ expects phase-encode along axis -2 (`W`), i.e. input tensors of shape
    `[1, 5*C, Kx, Ky, 2]` with bool mask `[1, 5*C, Kx, Ky, 1]`.
    """
    t0 = time.time()
    dev = torch.device(device)
    k_in = np.asarray(k_under)
    m_in = np.asarray(mask, dtype=bool)
    C, Ky, Kx, T = k_in.shape

    if m_in.shape != (Ky, Kx, T) or not T:
        raise ValueError("Incompatible or empty PromptMR+ mask")
    widths = window_acs_widths(m_in, periodic)
    if external_smaps is not None:
        if external_smaps.shape != (C, Ky, Kx) or not m_in.any():
            raise ValueError("Expected measured data and [C, Ky, Kx] external maps")
        if "sens_net" not in model._modules:
            raise TypeError("Expected a PromptMR+ model with a sens_net module")
        # Share the immutable cascades without modifying the loaded checkpoint.
        model = copy.copy(model)
        model._modules = model._modules.copy()
        model.sens_net = _FixedSensitivity(external_smaps, dev).eval()
    elif not min(widths):
        raise ValueError(f"No common central ACS in window at frame {widths.index(0)}")

    # The learned sensitivity network also receives masked_kspace. Enforce
    # support here so both sensitivity paths see exactly the acquired data.
    k_in = np.where(m_in[None], k_in, 0)
    if not np.isfinite(k_in).all():
        raise ValueError("Nonfinite acquired k-space")
    k_tr = np.transpose(k_in, (0, 2, 1, 3))       # [C, Kx, Ky, T]
    m_tr = np.transpose(m_in, (1, 0, 2))          # [Kx, Ky, T]
    rss_out = np.zeros((Ky, Kx, T), dtype=np.float32)

    for t in range(T):
        adj = _window(t, T, periodic)
        num_low_freq = torch.tensor([widths[t]], dtype=torch.long, device=dev)
        k_adj = np.stack([k_tr[:, :, :, ti] for ti in adj], axis=0).reshape(1, 5 * C, Kx, Ky)
        k_t = torch.view_as_real(torch.as_tensor(k_adj, dtype=torch.complex64, device=dev))
        m_adj = np.stack(
            [np.broadcast_to(m_tr[:, :, ti][None, :, :], (C, Kx, Ky)) for ti in adj],
            axis=0,
        ).reshape(1, 5 * C, Kx, Ky, 1)
        m_t = torch.as_tensor(m_adj, dtype=torch.bool, device=dev)
        with torch.no_grad():
            out = model(
                k_t,
                m_t,
                num_low_freq,
                mask_type=("cartesian",),
                compute_sens_per_coil=compute_sens_per_coil,
            )
        img_pred = out["img_pred"][0].detach().cpu().numpy().T
        rss_out[:, :, t] = img_pred
        del k_t, m_t, out

    elapsed = time.time() - t0
    return {
        "rss_reconstructed": rss_out,
        "seconds": float(elapsed),
        "acs_ky": min(widths),
        "acs_ky_by_frame": widths,
    }


__all__ = [
    "PROMPTMR_PLUS_REPO_URL",
    "PROMPTMR_PLUS_CKPT_URL",
    "CMR24_PROMPTMR_PLUS_CFG",
    "ensure_promptmr_plus_assets",
    "load_promptmr_plus_cmr24",
    "measure_contiguous_acs_lines",
    "window_acs_widths",
    "reconstruct_2dt_promptmr_plus",
]
