import json
import math
import sys

import pytest
import torch
from torch.nn import functional as F

from state_pretrain import run_anomaly, run_classification, run_experiment
from state_pretrain.losses.state_losses import StateConsistencyLoss
from state_pretrain.models.state_mtm import StateMTM


@pytest.mark.parametrize("mode", ["mode1", "mode2"])
def test_masked_decode_and_consistency(mode):
    model = StateMTM(3, 16, patch_size=4, d_model=8, depth=1, mode=mode, arch="v2")
    x = torch.randn(3, 16, 3) * 4 + 7
    torch.manual_seed(23)
    first = model(x)
    second = model(x)
    torch.manual_seed(23)
    recovered = model.reconstruct(x, mask_ratio=model.mask_ratio)
    batch = torch.arange(len(x))[:, None]
    torch.testing.assert_close(
        model._patches(recovered).transpose(1, 2)[batch, first.mask_indices].transpose(1, 2),
        first.reconstruction,
    )
    torch.testing.assert_close(
        model._patches(x).transpose(1, 2)[batch, first.mask_indices].transpose(1, 2),
        first.targets,
    )
    assert model.reconstruct(x).shape == x.shape
    criterion = StateConsistencyLoss(same_state_consistency=True)
    labels = torch.arange(len(x))

    def contrast(left, right):
        logits = F.normalize(left) @ F.normalize(right).T / criterion.temperature
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    local = [
        contrast(first.local_states[:, g, v], second.local_states[:, g, v])
        for g in range(first.local_states.size(1))
        for v in range(first.local_states.size(2))
    ]
    expected = torch.stack(local).mean() + contrast(
        first.global_state.mean(1), second.global_state.mean(1)
    )
    torch.testing.assert_close(criterion(first, second), expected)
    (criterion(first, second) + F.mse_loss(first.reconstruction, first.targets)).backward()
    for parameter in (model.mask_token, model.v2_global_gate, model.v2_patch_head.weight):
        assert parameter.grad.abs().sum() > 0


def test_forecast_and_classify():
    model = StateMTM(3, 16, patch_size=4, d_model=8, depth=1, horizon=5, num_classes=4, arch="v2").eval()
    x = torch.randn(2, 16, 3)
    visible, _ = model._partition(x, 0.0)
    encoded, stats = model._encode(x, visible)
    _, global_state = model._aggregate(model.state_projection(encoded), visible)
    assert model.forecast(x).shape == (2, 5, 3)
    torch.testing.assert_close(
        model.forecast(x), model.normalization.denormalize(model.forecasting_head(encoded), stats)
    )
    with torch.no_grad():
        model.v2_forecast_gate.fill_(0.5)
    fused = encoded + 0.5 * global_state[:, None, None]
    torch.testing.assert_close(
        model.forecast(x), model.normalization.denormalize(model.forecasting_head(fused), stats)
    )
    weights = model.v2_classification_pool(global_state).softmax(1)
    ch_repr = encoded.mean((2, 3))
    ch_weights = model.v2_channel_pool(ch_repr).softmax(1)
    features = torch.cat((
        (weights * global_state).sum(1),
        (ch_weights * ch_repr).sum(1),
        model.v2_channel_proj(ch_repr).flatten(1),
    ), dim=1)
    assert features.shape == (2, 2 * 8 + 3 * 4)
    assert model.v2_classification_head[1].p == 0.2
    assert model.classify(x).shape == (2, 4)
    torch.testing.assert_close(model.classify(x), model.v2_classification_head(features))


def test_chunked_decode_862_channels(monkeypatch):
    model = StateMTM(862, 8, patch_size=4, d_model=4, depth=1, arch="v2", encode_chunk_size=256).eval()
    sizes = []
    with torch.no_grad():
        hook = model.v2_channel_decoder.register_forward_pre_hook(
            lambda module, args: sizes.append(args[0].size(0))
        )
        x = torch.randn(1, 8, 862)
        recovered = model.reconstruct(x)
        hook.remove()
        monkeypatch.setattr(model, "encode_chunk_size", 8192)
        torch.testing.assert_close(recovered, model.reconstruct(x), atol=2e-6, rtol=1e-5)
    assert sizes == [256, 256, 256, 94]
    assert recovered.shape == x.shape


@pytest.mark.parametrize("runner", [run_experiment, run_classification, run_anomaly])
def test_v2_cli(runner, tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    args = [
        "--arch", "v2", "--dataset", "synthetic", "--device", "cpu",
        "--d_model", "8", "--depth", "1", "--patch_size", "4",
        "--pretrain_epochs", "1", "--ft_epochs", "1", "--out_json", str(path),
    ]
    if runner is run_anomaly:
        args += ["--win_size", "20", "--step", "20", "--ad_mask_ratio", "0.5", "--amp"]
    else:
        args += ["--lp_epochs", "1", "--patience", "1", "--encoder_lr_scale", "0.5"]
    if runner is run_experiment:
        args += ["--context_len", "16", "--horizons", "4", "--max_windows", "16", "--cosine_lr"]
        monkeypatch.setattr(sys, "argv", ["run_experiment", *args])
        runner.main()
    else:
        if runner is run_classification:
            args += ["--no-cosine_lr"]
        runner.main(args)
    report = json.loads(path.read_text())
    assert report["config"]["arch"] == "v2"
    assert math.isfinite(report["best_pretrain_loss"])
