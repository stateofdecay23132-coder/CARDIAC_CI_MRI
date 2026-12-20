import numpy as np
import pytest
from scripts import phase438_selection as policy


def test_inner_and_outer_data_are_separated(monkeypatch):
    cine = np.random.default_rng(438).random((8, 10, 8, 7), dtype=np.float32)
    corrupted = cine.copy()
    corrupted[:, :, [1, 3, 5], :] = 101.0
    corrupted[..., 1::2] = 202.0
    calls = []

    def predict(x, z, t, zq, tq, sp, *, method, steps, **kwargs):
        np.testing.assert_array_equal(x, cine[:, :, [0, 4, 7], ::2])
        np.testing.assert_array_equal(z, [0, 36, 63])
        np.testing.assert_array_equal(zq, [18, 54])
        np.testing.assert_array_equal(t, np.arange(0, 7, 2) / 7)
        np.testing.assert_array_equal(t, tq)
        assert sp == (1.5, 1.6) and steps == (30, 30)
        calls.append(method)
        return {"volume": np.zeros((8, 10, 2, 4))}

    monkeypatch.setattr(policy, "interpolate_cine", predict)
    first, second = [policy.forecast(a, (1.5, 1.6, 9)) for a in (cine, corrupted)]
    assert first == second
    assert first["selected"] == "linear_z_mag" and first["inner_target_count"] == 2
    assert tuple(calls) == policy.METHODS * 2


def test_insufficient_and_zero_control_data():
    with pytest.raises(ValueError, match="interior"):
        policy.forecast(np.zeros((8, 8, 3, 6)), (1, 1, 8))
    with pytest.raises(ValueError, match="Undefined"):
        policy.forecast(np.zeros((8, 8, 8, 6)), (1, 1, 8))
