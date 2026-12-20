"""Tests for the TCNRankNet PyTorch architecture."""

from pathlib import Path

import torch

from quant.models import TCNRankNet


def test_tcn_ranknet_shape_receptive_field_and_causality():
    torch.manual_seed(0)
    model = TCNRankNet(in_channels=22, hidden_channels=16, sequence_length=24).eval()
    assert model.dilations == [1, 2, 4]
    assert model.receptive_field == 29

    x = torch.randn(4, 22, 24)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (4, 1)
    assert torch.isfinite(y).all()

    # Verify left-only causal padding inside each residual block: changing future positions
    # must not affect earlier positions in the sequence.
    x_future = x.clone()
    x_future[:, :, 12:] += 10.0
    with torch.inference_mode():
        h1 = model.input_act(model.input_conv(x))
        h2 = model.input_act(model.input_conv(x_future))
        for block in model.blocks:
            h1 = block(h1)
            h2 = block(h2)
    assert torch.allclose(h1[:, :, :12], h2[:, :, :12], atol=0.0, rtol=0.0)


def test_frozen_deployment_checkpoint_loads_strictly():
    root = Path(__file__).resolve().parents[1] / "paper_trading/model_packages"
    for pkg_name in (
        "tcn_l24_repaired_final_pre2026",
        "tcn_l24_repaired_final_pre2026_v2",
        "tcn_l24_deterministic_pre2026",
    ):
        ckpt = root / pkg_name / "checkpoint.pt"
        model = TCNRankNet(
            in_channels=22,
            hidden_channels=16,
            sequence_length=24,
            dilations=[1, 2, 4],
            dropout=0.1,
        ).eval()
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        with torch.inference_mode():
            out = model(torch.zeros(2, 22, 24))
        assert out.shape == (2, 1) and torch.isfinite(out).all()
