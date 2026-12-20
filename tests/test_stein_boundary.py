"""Full real-coordinate Jacobians for complex singular shrinkage and finite FOV."""
import math

import numpy as np
import pytest
import torch

from inr4d.recon.stein_gd import (
    complex_gd_shrink_and_div, complex_gd_shrink_and_div_torch,
    llr_gd_denoise_and_div_torch,
)


def _real_trace(fn, x, eps=1e-5):
    trace = 0.0
    for index in np.ndindex(tuple(x.shape)):
        for axis in (1.0, 1j):
            perturb = torch.zeros_like(x)
            perturb[index] = eps * axis
            a = fn(x + perturb)[index]
            b = fn(x - perturb)[index]
            trace += ((a - b) / (2 * eps * axis)).real.item()
    return trace / (2 * x.numel())


def test_unbounded_mp_edge_and_rank_deficient_identity():
    y = 2.01
    x = torch.diag(torch.tensor([math.sqrt(2) * y, 0], dtype=torch.complex128))
    out, a, _ = complex_gd_shrink_and_div_torch(x, 1)
    f = math.sqrt(y*y - 4) / y
    # One active mode, diagonal term 1/f + f and one mixed pair 4*f.
    assert a.item() == pytest.approx((1 / f + 5 * f) / 8, rel=1e-12)
    assert a > 1
    assert a.item() == pytest.approx(_real_trace(
        lambda z: complex_gd_shrink_and_div_torch(z, 1)[0], x, eps=1e-6), rel=2e-8)
    batch = torch.stack([x, torch.zeros_like(x), x])
    result, alpha, _ = complex_gd_shrink_and_div_torch(batch, torch.tensor([0., 0., 1.]))
    assert torch.equal(result[:2], batch[:2])
    assert torch.equal(alpha[:2], torch.ones_like(alpha[:2]))
    torch.testing.assert_close(out, result[2])
    torch.testing.assert_close(a, alpha[2])


@pytest.mark.parametrize('wide', [False, True])
@pytest.mark.parametrize('gap', [0., 1e-13, 1e-8])
def test_repeated_active_singular_values_and_mixed_pairs(wide, gap):
    x = torch.diag(torch.tensor([4 + gap, 4j, 0.3], dtype=torch.complex128))
    x = torch.cat((x, torch.zeros_like(x[:1])))
    if wide:
        x = x.T.contiguous()
    denoised, alpha, rank = complex_gd_shrink_and_div_torch(x, .42)
    ref, div, r = complex_gd_shrink_and_div(x.numpy(), .42)
    assert r == rank.item() == 2
    np.testing.assert_allclose(denoised.numpy(), ref, atol=2e-14)
    assert alpha.item() == pytest.approx(div / (2 * x.numel()), abs=2e-13)
    assert alpha.item() == pytest.approx(_real_trace(
        lambda z: complex_gd_shrink_and_div_torch(z, .42)[0], x), abs=2e-8)


def test_extremely_close_modes_on_opposite_sides_of_mp_edge():
    # The mixed divided difference cannot be replaced by the repeated-active limit.
    gap = 1e-13
    x = torch.diag(torch.tensor([2 + gap, 2 - gap], dtype=torch.complex128))
    _, a, r = complex_gd_shrink_and_div_torch(x, .5)
    _, div, _ = complex_gd_shrink_and_div(x.numpy(), .5)
    assert r == 1 and torch.isfinite(a)
    assert a.item() == pytest.approx(div / 8, rel=1e-10)
    assert a > 1e6


@pytest.mark.parametrize('shape,p', [
    ((4, 4, 2), 3), ((3, 3, 5), 2), ((4, 5, 3), 2),
    ((3, 2, 4), 2), ((1, 3, 2), 5), ((3, 4, 2), 2),
])
def test_padded_global_trace_real_and_imaginary_coordinates(shape, p):
    rng = torch.Generator().manual_seed(8)
    x = torch.randn(shape, dtype=torch.complex128, generator=rng)
    g = .5 + torch.rand(shape[:2], generator=rng)
    kwargs = dict(patch_size=p, shift=(1, 2), g_map=g, edge_eps=0.)

    def run(z, variance=.22):
        return llr_gd_denoise_and_div_torch(z, variance, **kwargs)

    _, alpha, _ = run(x)
    assert alpha == pytest.approx(_real_trace(lambda z: run(z)[0], x), abs=2e-7)
    _, alpha_plain, _ = llr_gd_denoise_and_div_torch(x / g[..., None], .22,
                                                     patch_size=p, shift=(1, 2), edge_eps=0.)
    assert alpha == pytest.approx(alpha_plain, abs=2e-12)
    zeros = torch.zeros_like(x)
    identity, a, _ = run(zeros, 0.)
    assert a == pytest.approx(1., abs=1e-12)
    assert torch.equal(identity, zeros)


@pytest.mark.parametrize('v', [-1., float('nan'), float('inf')])
def test_reject_invalid_variance(v):
    x = torch.eye(2, dtype=torch.complex128)
    with pytest.raises(ValueError):
        complex_gd_shrink_and_div_torch(x, v)
    with pytest.raises(ValueError):
        complex_gd_shrink_and_div(x.numpy(), v)


@pytest.mark.parametrize("scale", [1e-13, 1e-5, 1., 1e9])
def test_fast_pilot_shrinkage_is_scale_equivariant(scale):
    x = torch.diag(torch.tensor([4., .6], dtype=torch.complex64))
    out, _, rank = complex_gd_shrink_and_div_torch(
        x * scale, noise_var=scale**2, use_fp64=False, compute_div=False, edge_eps=.001)
    expected = torch.diag(torch.tensor([math.sqrt(8.), 0.], dtype=x.dtype))
    torch.testing.assert_close(out / scale, expected, rtol=1e-6, atol=1e-7)
    assert rank.item() == 1
