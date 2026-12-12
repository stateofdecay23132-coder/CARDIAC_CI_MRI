"""Unit tests for pure-PyTorch nnU-Net v1 2D (Task027_ACDC) and OCMR XML spacing parser."""

from __future__ import annotations

import os
import numpy as np
import pytest
import torch

from inr4d.models.nnunet2d import (
    NNUNET_ACDC_EXPECTED_TENSORS,
    NNUNET_ACDC_TARGET_SPACING_MM,
    NNUNet2DACDC,
    load_nnunet_acdc_2d,
    predict_slice_2dt_nnunet,
    predict_volume_4d_nnunet,
)


def test_nnunet2d_architecture_tensor_count_and_forward_shape():
    model = NNUNet2DACDC(in_channels=1, num_classes=4)
    sd = model.state_dict()
    assert len(sd) == NNUNET_ACDC_EXPECTED_TENSORS
    x = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 4, 128, 128)
    assert torch.isfinite(y).all()


def test_nnunet2d_predict_slice_2dt_preserves_native_grid_and_simplex():
    model = NNUNet2DACDC(in_channels=1, num_classes=4).eval()
    rng = np.random.default_rng(7)
    # Anisotropic 0.55T-like grid (H=104, W=192, T=3) with spacing (2.94, 2.08) mm
    mag = np.abs(rng.standard_normal((104, 192, 3))).astype(np.float32)
    out = predict_slice_2dt_nnunet(
        model,
        mag,
        spacing_yx_mm=(2.9412, 2.0833),
        device="cpu",
        tta_mirror=False,
        batch_size=3,
    )
    assert out["probs"].shape == (4, 104, 192, 3)
    assert out["pred"].shape == (104, 192, 3)
    assert out["pred"].dtype == np.uint8
    np.testing.assert_allclose(out["probs"].sum(axis=0), 1.0, atol=1e-4)
    assert out["resampled_shape"][0] > 104  # resampled from 2.94 mm to 1.5625 mm


def test_nnunet2d_predict_volume_4d_parity_and_entropy():
    torch.manual_seed(0)
    model = NNUNet2DACDC(in_channels=1, num_classes=4).eval()
    rng = np.random.default_rng(19)
    sl = np.abs(rng.standard_normal((64, 64, 3))).astype(np.float32)
    out_2d = predict_slice_2dt_nnunet(
        model,
        sl,
        spacing_yx_mm=NNUNET_ACDC_TARGET_SPACING_MM,
        device="cpu",
        tta_mirror=False,
        batch_size=3,
        use_amp=False,
    )
    out_4d = predict_volume_4d_nnunet(
        model,
        sl[:, :, None, :],
        spacing_yx_mm=NNUNET_ACDC_TARGET_SPACING_MM,
        device="cpu",
        tta_mirror=False,
        batch_size=3,
        use_amp=False,
    )
    assert out_4d["pred"].shape == (64, 64, 1, 3)
    assert out_4d["pred"].dtype == np.uint8
    assert 0.0 <= out_4d["fg_entropy"] <= 1.0
    np.testing.assert_array_equal(out_4d["pred"][:, :, 0, :], out_2d["pred"])


def test_nnunet2d_fail_loud_on_corrupted_state_dict(tmp_path):
    bad_ckpt = tmp_path / "bad_nnunet.model"
    torch.save({"state_dict": {"fake.weight": torch.zeros(1)}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="Expected 98 tensors"):
        load_nnunet_acdc_2d(checkpoint_path=str(bad_ckpt), device="cpu")


@pytest.mark.skipif(
    not os.path.isfile(
        "data/nnunet_acdc/2d/Task027_ACDC/nnUNetTrainerV2__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model"
    ),
    reason="Official nnU-Net 2D Task027_ACDC checkpoint not cached locally",
)
def test_nnunet2d_official_checkpoint_loads_strictly():
    model = load_nnunet_acdc_2d(device="cpu")
    assert len(model.state_dict()) == NNUNET_ACDC_EXPECTED_TENSORS


@pytest.mark.skipif(
    not os.path.isfile("data/ocmr/fs_0151_0_55T.h5"),
    reason="Local OCMR 0.55T sample not present",
)
def test_ocmr_xml_physical_spacing_parsing():
    from inr4d.data.ocmr import load_ocmr_h5

    sl = load_ocmr_h5("data/ocmr/fs_0151_0_55T.h5")
    dy, dx = sl.meta["spacing_yx_mm"]
    assert 2.8 < dy < 3.1
    assert 1.9 < dx < 2.2
    assert sl.meta["fov_x_mm"] == pytest.approx(400.0, abs=1.0)
    assert sl.meta["fov_y_mm"] == pytest.approx(305.882, abs=1.0)
