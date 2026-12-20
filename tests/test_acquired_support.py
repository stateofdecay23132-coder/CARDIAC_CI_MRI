"""Independent checks of the reconstruction boundary. No scans or model weights."""
import numpy as np
import pytest
import torch

from inr4d.recon.multicoil import (
    MultiCoilKTOperator, estimate_coil_maps_walsh, prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import (
    kt_linear_multicoil_recon, kt_pca_multicoil_recon,
    llr_gd_fista_step_recon, llr_gd_vamp_recon,
)
from scripts.run_phase3h import measure
from scripts.run_phase4a_4a3 import _reconstruct_grids


def _data(shape, seed=4):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("axis", [0, 1, None])
@pytest.mark.parametrize("periodic", [True, False])
def test_interpolate_actual_pe_lines_and_never_seen_pixels(axis, periodic):
    h, w, t = 4, 5, 5
    k = _data((1, h, w, t))
    mask = np.zeros((h, w, t), bool)
    mask[1:, :, 1::2] = True
    if axis == 1:
        mask[:] = False
        mask[:, 1:, 1::2] = True  # First column is never sampled.
    if axis is None:
        mask[2, 3] = [True, False, False, False, False]
    smaps = np.ones((1, h, w), np.complex64)
    expected = np.zeros_like(k[0])
    for i, j in np.ndindex(h, w):
        obs = np.flatnonzero(mask[i, j])
        if len(obs):
            expected[i, j] = np.interp(np.arange(t), obs, k[0, i, j, obs],
                                       period=t if periodic else None)
    poisoned = np.where(mask[None], k, np.nan)
    x = kt_linear_multicoil_recon(poisoned, mask, smaps, periodic=periodic)
    axes = (0, 1)
    result = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=axes),
                                        axes=axes, norm="ortho"), axes=axes)
    np.testing.assert_allclose(result, expected, atol=6e-7)


def test_measured_zero_counts_as_walsh_hit():
    k = _data((2, 4, 4, 3))
    mask = np.ones(k.shape[1:], bool)
    mask[..., -1] = False
    k[0, :, 1:, 0] = 0
    reference = estimate_coil_maps_walsh(k[..., :2].sum(axis=-1) / 2, kernel_size=3,
                                         acs_window=False)
    maps = estimate_coil_maps_walsh(np.where(mask[None], k, np.nan), mask=mask,
                                    kernel_size=3, acs_window=False)
    np.testing.assert_allclose(maps, reference, atol=2e-6)


def test_prewhitening_acquired_margin_median_and_hermitian_covariance():
    k = _data((2, 4, 16, 4))
    mask = np.zeros(k.shape[1:], bool)
    mask[1, :, 2] = True  # Only eight observed margin points.
    noise = _data((2, 128), seed=9).astype(np.complex128)
    noise[1] += (0.1 + 0.5j) * noise[0]
    white, w, sigma = prewhiten_multicoil_kspace(np.where(mask[None], k, np.nan),
                                                noise, shrink=0, mask=mask)
    assert sigma == 1 and not np.any(white[:, ~mask])
    cov = w @ np.cov(noise) @ w.conj().T
    np.testing.assert_allclose(cov / cov[0, 0], np.eye(2), atol=2e-14)
    edges = white[:, 1, np.r_[0:4, 12:16], 2]
    assert np.median(abs(edges)**2) == pytest.approx(np.log(2), rel=2e-6)
    assert prewhiten_multicoil_kspace(k, mask=np.zeros_like(mask))[2] == 0


def test_unmeasured_samples_cannot_influence_basis_pilot_or_calibration():
    h, w, t = 12, 12, 5
    k = _data((2, h, w, t))
    mask = np.zeros((h, w, t), bool)
    mask[5:7] = True
    mask[1:4, :, 0::2] = True
    mask[8:11, :, 1::2] = True
    empty = np.where(mask[None], k, 0)
    poisoned = np.where(mask[None], k, np.nan)
    clean = measure(empty, None, mask, torch.device('cpu'))
    for orig, other in zip(clean, measure(poisoned, None, mask, torch.device('cpu'))):
        np.testing.assert_array_equal(orig, other)
    maps = clean[2]
    for solve, kwargs in [
        (kt_pca_multicoil_recon, dict(n_basis=2, warm_start=torch.zeros(h, w, t))),
        (llr_gd_fista_step_recon, dict(step_size=0.5, patch_size=4, use_g_map=False)),
        (llr_gd_vamp_recon, dict(patch_size=4, use_g_map=False, cg_iters=2)),
    ]:
        def recon(data):
            return solve(data, mask, maps, noise_var=0.1, max_iter=2, **kwargs)["reconstructed"]
        ref = recon(empty)
        assert np.isfinite(ref).all()
        np.testing.assert_array_equal(ref, recon(poisoned))

    def grids(data):
        item = dict(z_idx=0, mask=mask, k_under=data)
        return _reconstruct_grids([item], 'cpu', {'uniform': None})['uniform']
    np.testing.assert_array_equal(grids(empty), grids(poisoned))
    with pytest.raises(ValueError, match="Nonfinite acquired"):
        measure(np.where(mask[None], np.nan, k), None, mask, torch.device("cpu"))


def test_batched_adjoint_no_accidental_temporal_or_coil_broadcast():
    s = torch.as_tensor(_data((3, 3, 4))).to(torch.complex128)
    m = torch.rand((3, 4, 2), generator=torch.Generator().manual_seed(3)) > .35
    op = MultiCoilKTOperator(s, m)
    x = torch.as_tensor(_data((2, 3, 4, 2), seed=5)).to(s)
    y = torch.as_tensor(_data((2, 3, 3, 4, 2), seed=6)).to(s)
    torch.testing.assert_close(torch.vdot(op.forward(x).flatten(), y.flatten()),
                               torch.vdot(x.flatten(), op.adjoint(y).flatten()),
                               atol=2e-13, rtol=2e-13)
    with pytest.raises(ValueError):
        op.forward(x[..., :1])
    with pytest.raises(ValueError):
        op.adjoint(y[:, :1])
