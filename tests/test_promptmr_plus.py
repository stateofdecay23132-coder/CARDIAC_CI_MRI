"""Lightweight unit tests for the official PromptMR+ wrapper (no checkpoint download)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from inr4d.models.promptmr_plus import (
    _extract_promptmr_state_dict,
    measure_contiguous_acs_lines,
    window_acs_widths,
    reconstruct_2dt_promptmr_plus,
)
from inr4d.recon.multicoil import make_vd_kt_mask, make_vista_kt_mask


def test_extract_promptmr_state_dict_filters_loss_and_rejects_unexpected():
    sd = {
        "promptmr.conv.weight": torch.zeros(1),
        "loss.w": torch.zeros(1),
    }
    clean = _extract_promptmr_state_dict(sd)
    assert list(clean.keys()) == ["conv.weight"]
    assert torch.equal(clean["conv.weight"], sd["promptmr.conv.weight"])

    with pytest.raises(RuntimeError):
        _extract_promptmr_state_dict({
            "promptmr.conv.weight": torch.zeros(1),
            "other.weight": torch.zeros(1),
        })


@pytest.mark.parametrize("ky,width", [(4, 0), (4, 4), (15, 6), (16, 5), (18, 8), (19, 1)])
def test_measured_acs_matches_official_centered_interval(ky, width):
    mask = np.zeros((ky, 4), dtype=bool)
    start = (ky - width + 1) // 2
    mask[start:start + width] = True
    assert measure_contiguous_acs_lines(mask) == width


def test_acs_does_not_union_frames_or_ignore_incomplete_readout():
    mask = np.zeros((20, 4, 7), dtype=bool)
    mask[9:11] = True
    mask[8:14, :, 0] = True
    assert measure_contiguous_acs_lines(mask[:, 0, :]) == 2
    mask[10, 2, 0] = False
    assert window_acs_widths(mask, False) == [0, 0, 0, 2, 2, 2, 2]
    assert window_acs_widths(mask, True) == [0, 0, 0, 2, 2, 0, 0]
    with pytest.raises(ValueError, match="No common central ACS"):
        reconstruct_2dt_promptmr_plus(None, np.zeros((1, *mask.shape)), mask, device="cpu")


def test_acs_even_vista_and_vd():
    for make_mask in (make_vista_kt_mask, make_vd_kt_mask):
        mask, _ = make_mask(180, 32, 10, accel=8., pe_axis=0)
        assert measure_contiguous_acs_lines(mask[:, 0, :]) == 8


class _MockPromptMR(nn.Module):
    def __init__(self, C: int, T: int, mask_ky_kx_t: np.ndarray):
        super().__init__()
        self.C = C
        self.T = T
        self.mask_ref = mask_ky_kx_t
        self.calls: list[dict] = []

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: torch.Tensor,
        mask_type=("cartesian",),
        compute_sens_per_coil: bool = False,
    ) -> dict:
        assert masked_kspace.shape[0] == 1
        assert masked_kspace.shape[-1] == 2
        assert mask.shape[0] == 1
        assert mask.shape[1] == masked_kspace.shape[1]
        assert mask.shape[-1] == 1
        assert mask.dtype == torch.bool
        assert masked_kspace.shape[-2] == mask.shape[-2]
        assert int(num_low_frequencies[0].item()) >= 4

        t = len(self.calls)
        adj = [(t + dt) % self.T for dt in (-2, -1, 0, 1, 2)]
        C = self.C
        # Verify each adjacent frame block and spatial axis orientation
        assert masked_kspace.shape == (1, 5 * C, 4, 6, 2)
        for a_i, ti in enumerate(adj):
            blk = masked_kspace[0, a_i * C : (a_i + 1) * C]
            acquired = torch.as_tensor(self.mask_ref[:, :, ti].T, device=mask.device)
            assert torch.equal(blk[..., 0], (acquired * (ti + 1)).expand(C, -1, -1).float())
            # Spatial axes [H=Kx, W=Ky]: imag = ky * 100 + kx
            h_idx = torch.arange(4).view(4, 1).expand(4, 6)
            w_idx = torch.arange(6).view(1, 6).expand(4, 6)
            expected_imag = (w_idx * 100 + h_idx).float()
            assert torch.equal(blk[..., 1], (expected_imag * acquired).expand(C, -1, -1))
            m_blk = mask[0, a_i * C : (a_i + 1) * C, :, :, 0]
            assert torch.equal(m_blk, acquired.expand(C, -1, -1))

        self.calls.append({
            "shape": tuple(masked_kspace.shape),
            "mask_shape": tuple(mask.shape),
            "mask_dtype": mask.dtype,
            "num_low_freq": int(num_low_frequencies[0].item()),
        })
        # Return [1, H=Kx, W=Ky] spatial code ky*100+kx from central adjacent block imag
        out_img = masked_kspace[0, 2 * C, :, :, 1].unsqueeze(0).to(torch.float32)
        return {"img_pred": out_img}


def test_reconstruct_2dt_promptmr_plus_axis_and_periodic_wrap():
    C, Ky, Kx, T = 2, 6, 4, 7
    k_under = np.zeros((C, Ky, Kx, T), dtype=np.complex64)
    for t in range(T):
        for ky in range(Ky):
            for kx in range(Kx):
                k_under[:, ky, kx, t] = complex(t + 1, ky * 100 + kx)
    mask = np.zeros((Ky, Kx, T), dtype=bool)
    for t in range(T):
        for ky in range(Ky):
            for kx in range(Kx):
                mask[ky, kx, t] = ((ky + 3 * kx + 5 * t) % 2) == 0

    mask[1:5, :, :] = True
    mock = _MockPromptMR(C=C, T=T, mask_ky_kx_t=mask)
    res = reconstruct_2dt_promptmr_plus(mock, k_under, mask, device="cpu", compute_sens_per_coil=True)

    assert len(mock.calls) == T
    assert all(c["shape"] == (1, 5 * C, Kx, Ky, 2) for c in mock.calls)
    assert all(c["mask_shape"] == (1, 5 * C, Kx, Ky, 1) for c in mock.calls)
    assert all(c["mask_dtype"] == torch.bool for c in mock.calls)

    rss = res["rss_reconstructed"]
    assert rss.shape == (Ky, Kx, T)
    assert rss.dtype == np.float32
    for t in range(T):
        for ky in range(Ky):
            for kx in range(Kx):
                assert rss[ky, kx, t] == np.float32(ky * 100 + kx if mask[ky, kx, t] else 0)
    poisoned = np.where(mask[None], k_under, np.nan)
    replay = reconstruct_2dt_promptmr_plus(_MockPromptMR(C, T, mask), poisoned, mask, device="cpu")
    np.testing.assert_array_equal(replay["rss_reconstructed"], rss)
    poisoned[0, 2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite acquired"):
        reconstruct_2dt_promptmr_plus(None, poisoned, mask, device="cpu")
    assert res["acs_ky"] >= 4
    assert res["seconds"] >= 0.0


class _RecordingPromptMR(nn.Module):
    def __init__(self, C: int, T: int):
        super().__init__()
        self.C = C
        self.T = T
        self.adj_seen: list[list[int]] = []

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: torch.Tensor,
        mask_type=("cartesian",),
        compute_sens_per_coil: bool = False,
    ) -> dict:
        # Decode at a fully acquired central line, including at both endpoints.
        adj = []
        for a_i in range(5):
            val = masked_kspace[0, a_i * self.C, 0, 3, 0]
            adj.append(int(round(float(val.item()))) - 1)
        self.adj_seen.append(adj)
        out_img = masked_kspace[0, 2 * self.C, :, :, 1].unsqueeze(0).to(torch.float32)
        return {"img_pred": out_img}


def test_reconstruct_2dt_promptmr_plus_nonperiodic_clamping():
    C, Ky, Kx, T = 2, 6, 4, 7
    k_under = np.zeros((C, Ky, Kx, T), dtype=np.complex64)
    for t in range(T):
        for ky in range(Ky):
            for kx in range(Kx):
                k_under[:, ky, kx, t] = complex(t + 1, ky * 100 + kx)
    mask = np.zeros((Ky, Kx, T), dtype=bool)
    for t in range(T):
        for ky in range(Ky):
            for kx in range(Kx):
                mask[ky, kx, t] = ((ky + 3 * kx + 5 * t) % 2) == 0

    mask[1:5, :, :] = True
    mock = _RecordingPromptMR(C=C, T=T)
    res = reconstruct_2dt_promptmr_plus(
        mock, k_under, mask, device="cpu", compute_sens_per_coil=True, periodic=False
    )
    assert len(mock.adj_seen) == T
    assert mock.adj_seen[0] == [0, 0, 0, 1, 2]
    assert mock.adj_seen[T - 1] == [T - 3, T - 2, T - 1, T - 1, T - 1]
    assert res["rss_reconstructed"].shape == (Ky, Kx, T)
