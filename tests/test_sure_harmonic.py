import numpy as np
import pytest

from inr4d.recon.sure_harmonic import (
    combine, dynamic_direction, fold_statistics, inner_blocks, robust_alpha,
)


def _complex(rng, shape):
    return rng.standard_normal(shape) + 1j*rng.standard_normal(shape)


def _encode(x, maps):
    axes = (1, 2)
    img = np.fft.ifftshift(maps[..., None]*x, axes=axes)
    return np.fft.fftshift(np.fft.fft2(img, axes=axes, norm="ortho"), axes=axes)


@pytest.mark.parametrize("n", [2, 4])
def test_observed_phase_projection_and_gauge(n):
    rng = np.random.default_rng(234)
    shape = (n, n, 5)
    maps = _complex(rng, (3, n, n))
    h, s = [_complex(rng, shape) for _ in range(2)]
    m = np.ones(shape, dtype=bool)
    m[::2, :, [0, 3]] = False
    m[1::2, :, 1] = False
    # Static errors in coil k-space can be arbitrarily large. They must
    # contribute exactly zero to a *dynamic* directional slope.
    static = 100*_complex(rng, (3, n, n, 1))
    target = _encode(h + .37*(s-h), maps) + static
    stats = fold_statistics(np.where(m, target, np.nan), m, maps, h, s)
    assert robust_alpha([stats]*4) == pytest.approx(.37, abs=1e-12)
    assert stats["residual2"] == pytest.approx(.37**2 * stats["d"], abs=1e-11)
    gauge = np.exp(1j * rng.normal(size=(n, n)))
    other = fold_statistics(target, m, maps*gauge.conj(), h*gauge[..., None], s*gauge[..., None])
    assert other == pytest.approx(stats, rel=1e-12)
    x = combine(h, s, .37)
    np.testing.assert_allclose(x.mean(-1), h.mean(-1), atol=1e-14)
    np.testing.assert_array_equal(combine(h, s, 0), h)
    np.testing.assert_allclose(dynamic_direction(h, combine(h, s, 1)),
                               dynamic_direction(h, s), atol=1e-14)
    # Independently compute the observed, temporally de-meaned loss.
    def loss(x):
        residual = target - _encode(x, maps)
        total = 0
        for j in range(n):
            error = residual[:, j][..., m[j, 0]]
            total += np.linalg.norm(error - error.mean(-1, keepdims=True))**2
        return total
    for a in (0., .37, .9, 1.):
        predicted = stats["residual2"] - 2*a*stats["b"] + a*a*stats["d"]
        assert loss(combine(h, s, a)) == pytest.approx(predicted, abs=1e-10)


def test_folds_exclude_singletons_centre_and_acs():
    m = np.zeros((48, 8, 6), dtype=bool)
    m[::2, :, 1:4] = True
    m[1::2, :, 0] = True
    m[4] = True
    blocks = inner_blocks(m)
    assert len(blocks) == 4
    all_rows = np.sum(blocks, axis=0)
    selected = (abs(np.arange(48)-24) > 6) & (m[:, 0].sum(-1) == 3)
    np.testing.assert_array_equal(all_rows, m & selected[:, None, None])
    for block in blocks:
        assert not np.any((m & ~block).any((1, 2)) & block.any((1, 2)))
    assert not inner_blocks(m[:8])
    m[0, 0, 0] = True
    with pytest.raises(ValueError):
        inner_blocks(m)


def test_minimax_and_no_dynamic_evidence():
    rng = np.random.default_rng(1)
    for _ in range(20):
        b = rng.normal(.45, 1, size=4)
        d = rng.lognormal(size=4)
        stats = [dict(b=bi, d=di) for bi, di in zip(b, d)]
        a = robust_alpha(stats)
        slopes = (b.sum()-b)/(d.sum()-d)
        loss = lambda x: (x*x - 2*x*slopes).max(-1)
        assert 0 <= a <= 1 and loss(a) <= 0.
        assert loss(a) <= loss(np.linspace(0, 1, 1001)[:, None]).min()+1e-13
        assert a*a*d.sum() <= 2*a*b.sum() + 1e-13
    assert robust_alpha([dict(b=99, d=5)] + [dict(b=-1, d=1)]*3) == 0
    assert robust_alpha([dict(b=0, d=0)]*4) == robust_alpha([]) == 0
    assert robust_alpha([dict(b=5, d=2)]*4) == 1
    with pytest.raises(ValueError):
        robust_alpha([dict(b=1, d=1)])
    with pytest.raises(ValueError):
        robust_alpha([dict(b=np.nan, d=1)]*4)
    z = np.full((3, 4, 10), 1.01+2j, dtype=np.complex64)
    np.testing.assert_array_equal(dynamic_direction(z, z*2), 0)
    with pytest.raises(ValueError):
        combine(z, z, np.nan)
    with pytest.raises(ValueError):
        fold_statistics(z[None], np.ones_like(z, dtype=bool) & (np.arange(10)==0),
                        z[None, ..., 0], z, z)
