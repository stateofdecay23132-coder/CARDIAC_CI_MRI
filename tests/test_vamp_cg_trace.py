"""Finite-CG sensitivity checks independent of the reconstruction benchmarks."""
import math

import numpy as np
import pytest
import torch

from inr4d.recon.multicoil import MultiCoilKTOperator
from inr4d.recon.vamp import _cg_lmmse_solve, _cg_lmmse_with_trace, llr_gd_vamp_recon


def _probe(x, gen):
    bits = torch.randint(0, 2, (*x.shape, 2), generator=gen, device="cpu")
    return torch.view_as_complex((2 * bits - 1).to(x.real.dtype)) / math.sqrt(2)


@pytest.mark.parametrize("inference", [False, True])
def test_one_cg_step_is_not_a_linear_inverse(inference):
    with torch.inference_mode(inference):
        # Fully sampled unitary FFT, S^H S = diag(1,3), hence B = diag(2,4).
        rhs = torch.tensor([[[1.], [0.]]], dtype=torch.complex128)
        s = torch.tensor([[[1., math.sqrt(3)]]], dtype=torch.complex128)
        op = MultiCoilKTOperator(s, torch.ones_like(rhs, dtype=torch.bool))
        x0 = torch.zeros_like(rhs)
        result, alpha = _cg_lmmse_with_trace(op, rhs, 1., 1., x0, 1, 2,
                                              torch.Generator().manual_seed(8))
        torch.testing.assert_close(result, .5 * rhs)
        assert alpha == pytest.approx(.5, abs=1e-13)

        z = _probe(rhs, torch.Generator().manual_seed(8))
        old = _cg_lmmse_solve(op, z, 1., 1., cg_iters=1)
        assert torch.vdot(z.flatten(), old.flatten()).real.item() / 2 == pytest.approx(1 / 3)
        generic = torch.ones_like(rhs)
        _, exact = _cg_lmmse_with_trace(op, generic, 1., 1., x0, 2, 2,
                                         torch.Generator().manual_seed(8))
        assert exact == pytest.approx(3 / 8, abs=1e-13)


def test_two_fresh_probes_match_warm_started_directional_derivatives():
    g = torch.Generator().manual_seed(69)
    s = torch.randn(3, 3, 4, generator=g, dtype=torch.complex128)
    mask = torch.rand(3, 4, 2, generator=g) > .35
    op = MultiCoilKTOperator(s, mask)
    rhs = torch.randn(3, 4, 2, generator=g, dtype=s.dtype)
    initial = torch.randn(3, 4, 2, generator=g, dtype=s.dtype)
    batch, control = (torch.Generator().manual_seed(19) for _ in range(2))
    precision = 1.7

    def cg(b):
        return _cg_lmmse_solve(op, b, 2., precision, x0=initial, cg_iters=3)

    estimates = []
    for _ in range(2):
        x, a = _cg_lmmse_with_trace(op, rhs, 2., precision, initial, 3, 2, batch)
        torch.testing.assert_close(x, cg(rhs), atol=2e-13, rtol=2e-13)
        vals = []
        for _ in range(2):
            z = _probe(rhs, control)
            eps = 1.e-5
            step = eps * precision * z
            tangent = (cg(rhs + step) - cg(rhs - step)) / (2 * eps)
            vals.append(torch.vdot(z.flatten(), tangent.flatten()).real.item() / z.numel())
        assert a == pytest.approx(np.mean(vals), abs=2e-9)
        estimates.append(a)
    assert estimates[0] != estimates[1]
    assert torch.equal(batch.get_state(), control.get_state())


def test_vamp_keeps_raw_and_clipped_values_separate():
    mask = np.ones((4, 4, 3), bool)
    s = np.ones((1, 4, 4), np.complex64)
    k = np.zeros((1, 4, 4, 3), np.complex64)
    k[0, 2, 2] = 30.
    result = llr_gd_vamp_recon(k, mask, s, noise_var=.1, max_iter=1,
                               patch_size=2, alpha_max=.15, use_g_map=False)
    h = result["history"]
    assert h["alpha1"][0] > .15
    assert h["alpha1_used"] == [.15]
    np.testing.assert_array_equal(h["alpha2_used"], np.clip(h["alpha2"], .01, .96))
