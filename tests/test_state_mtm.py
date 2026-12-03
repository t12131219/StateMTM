import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from state_pretrain import analyze_mechanisms, run_classification, run_experiment
from state_pretrain.data.dataset import ETTForecastDataset, SyntheticLaggedStateDataset
from state_pretrain.layers.decomposition import MultiScaleDecomposition, RevIN
from state_pretrain.layers.soft_connection import LagAwareSoftAttention
from state_pretrain.losses.state_losses import AutomaticWeightedLoss, StateConsistencyLoss
from state_pretrain.models.state_mtm import StateMTM


@pytest.fixture(scope="module", autouse=True)
def use_two_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def build_model(mode="mode2", **kwargs):
    return StateMTM(3, 32, patch_size=4, d_model=16, depth=1, mode=mode,
                    horizon=6, num_classes=4, top_k=5, **kwargs)


def test_chunked_encoding_matches_outputs_and_gradients():
    reference = build_model()
    chunked = build_model(encode_chunk_size=3)
    chunked.load_state_dict(reference.state_dict())
    x = torch.randn(2, 32, 3)
    visible, _ = reference._partition(x, 0.4)

    expected, _ = reference._encode(x, visible)
    actual, _ = chunked._encode(x, visible)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for actual_param, expected_param in zip(chunked.encoder.parameters(), reference.encoder.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, atol=1e-5, rtol=1e-5)


def test_mechanisms_linear_cka_on_cpu():
    x = torch.tensor([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    assert analyze_mechanisms.linear_cka(x, 2 * x.flip(1) + 3) == pytest.approx(1.0)
    assert analyze_mechanisms.linear_cka(x[:, :1], x[:, 1:]) == pytest.approx(0.0)
    model = build_model(encode_chunk_size=3)
    batches = [(torch.randn(2, 32, 3), None)]
    assert analyze_mechanisms.encoder_cka(model, batches, torch.device("cpu")) == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["mode1", "mode2"])
def test_shapes_and_pretraining_gradients(mode):
    torch.manual_seed(8)
    model = build_model(mode)
    x = torch.randn(4, 32, 3)
    first, second = model(x), model(x)
    assert first.reconstruction.shape == first.targets.shape == (4, 3, 3, 4)
    assert first.global_state.shape == (4, 8, 16)
    expected_local = (4, 5, 3, 16) if mode == "mode1" else (4, 3, 5, 16)
    assert first.local_states.shape == expected_local
    partition = torch.cat((first.visible_indices, first.mask_indices), dim=1)
    assert torch.equal(partition.sort(dim=1).values, torch.arange(8).expand(4, -1))
    assert not torch.equal(first.mask_indices, second.mask_indices)

    reconstruction = F.mse_loss(first.reconstruction, first.targets)
    consistency = StateConsistencyLoss()(first, second)
    weighting = AutomaticWeightedLoss()
    loss = weighting(reconstruction, consistency)
    tensors = (first.reconstruction, first.global_state, first.local_states, loss)
    assert all(torch.isfinite(tensor).all() for tensor in tensors)
    torch.testing.assert_close(
        loss, (reconstruction + consistency) / 2 + 2 * torch.tensor(2.0).log()
    )
    loss.backward()
    for parameter in (
        model.frequency_embedding.weight, model.encoder.layers[0].linear1.weight,
        model.state_projection[1].weight, model.aggregation.lag_bias.weight,
        model.decoder[0].weight, weighting.log_scales,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@pytest.mark.parametrize("mode", ["mode1", "mode2"])
def test_masking_excludes_hidden_values_and_unmasked_heads_work(mode):
    model = build_model(mode).eval()
    x = torch.randn(3, 32, 3)
    torch.manual_seed(42)
    masked = model(x)
    hidden = torch.zeros(3, 8, dtype=torch.bool).scatter_(1, masked.mask_indices, True)
    changed = x + 1000 * hidden.repeat_interleave(4, dim=1).unsqueeze(-1)
    torch.manual_seed(42)
    perturbed = model(changed)
    torch.testing.assert_close(masked.reconstruction, perturbed.reconstruction, rtol=0, atol=0)
    torch.testing.assert_close(masked.global_state, perturbed.global_state, rtol=0, atol=0)
    torch.testing.assert_close(perturbed.targets - masked.targets, torch.full_like(masked.targets, 1000))

    full = model(x, mask_ratio=0)
    assert full.reconstruction.shape == (3, 3, 0, 4)
    assert torch.equal(full.visible_indices, torch.arange(8).expand(3, -1))
    assert not torch.allclose(full.global_state, masked.global_state)
    forecast, logits = model.forecast(x), model.classify(x)
    assert forecast.shape == (3, 6, 3)
    assert logits.shape == (3, 4)
    assert torch.isfinite(forecast).all() and torch.isfinite(logits).all()
    (forecast.square().mean() + logits.square().mean()).backward()
    assert model.forecasting_head.linear.weight.grad.abs().sum() > 0
    assert model.classification_head.score.weight.grad.abs().sum() > 0


def test_modes_produce_distinct_global_states():
    mode1, mode2 = build_model("mode1").eval(), build_model().eval()
    assert mode2.mode == "mode2"
    mode2.load_state_dict(mode1.state_dict())
    x = torch.randn(2, 32, 3)
    assert not torch.allclose(
        mode1(x, mask_ratio=0).global_state, mode2(x, mask_ratio=0).global_state
    )


@pytest.mark.parametrize("mode", ["mode1", "mode2"])
@torch.no_grad()
def test_shared_private_routes_private_features_only_to_prediction_heads(mode):
    torch.manual_seed(12)
    model = build_model(mode, use_shared_private=True).eval()
    legacy = build_model(mode, use_shared_private=False).eval()
    legacy.load_state_dict({
        name: model.state_dict()[name] for name in legacy.state_dict()
    })
    assert legacy.private_proj is None
    x = torch.randn(2, 32, 3)

    torch.manual_seed(42)
    baseline = legacy(x)
    torch.manual_seed(42)
    before = model(x)
    forecast_before = model.forecast(x)
    torch.testing.assert_close(baseline.local_states, before.local_states)
    torch.testing.assert_close(baseline.global_state, before.global_state)
    assert baseline.reconstruction.shape == before.reconstruction.shape
    assert legacy.forecast(x).shape == forecast_before.shape

    model.private_proj.weight.mul_(2)
    torch.manual_seed(42)
    after = model(x)
    torch.testing.assert_close(before.local_states, after.local_states, rtol=0, atol=0)
    torch.testing.assert_close(before.global_state, after.global_state, rtol=0, atol=0)
    assert not torch.allclose(before.reconstruction, after.reconstruction)
    assert not torch.allclose(forecast_before, model.forecast(x))


@pytest.mark.parametrize(("channels", "options", "expected", "ratio"), [
    (7, {}, None, None),
    (16, {}, None, None),
    (21, {}, None, 0.20),
    (64, {}, None, 0.20),
    (21, {"adaptive_topk": False}, None, None),
    (7, {"top_k": 4}, 4, None),
    (21, {"top_k": 4}, 4, None),
    (21, {"top_k": 4, "adaptive_topk": False}, 4, None),
])
def test_adaptive_top_k(channels, options, expected, ratio):
    model = StateMTM(channels, 16, d_model=8, depth=1, **options)
    assert model.effective_top_k == model.aggregation.top_k == expected
    assert model.aggregation.top_k_ratio == ratio


@pytest.mark.parametrize(("keys", "override", "expected"), [
    (7, None, None),
    (20, None, 8),
    (58, None, 12),
    (58, 3, 3),
])
def test_proportional_top_k(keys, override, expected):
    torch.manual_seed(6)
    attention = LagAwareSoftAttention(8, 2, max_lag=3, top_k=override, top_k_ratio=0.20)
    reference = LagAwareSoftAttention(8, 2, max_lag=3, top_k=expected)
    reference.load_state_dict(attention.state_dict())
    inputs = torch.randn(2, 3, 8), torch.randn(2, keys, 8)
    positions = torch.arange(3).expand(2, -1), torch.arange(keys).expand(2, -1)
    torch.testing.assert_close(attention(*inputs, *positions), reference(*inputs, *positions))


@pytest.mark.parametrize("affine", [False, True])
def test_normalization_and_decomposition(affine):
    x = torch.randn(2, 16, 3)
    normalizer = RevIN(3, affine)
    if affine:
        with torch.no_grad():
            normalizer.weight.fill_(2)
            normalizer.bias.fill_(0.5)
    normalized, stats = normalizer(x)
    torch.testing.assert_close(normalizer.denormalize(normalized, stats), x)
    views = MultiScaleDecomposition(kernels=(3, 6), patch_size=4)(normalized)
    assert views.frequency.shape == (2, 3, 4, 3)
    patches = normalized.transpose(1, 2).unfold(-1, 4, 4)
    torch.testing.assert_close(views.frequency, torch.fft.rfft(patches, norm="ortho").abs())
    for trend, seasonal in zip(views.trends, views.seasonals):
        torch.testing.assert_close(trend + seasonal, normalized)


def test_top_k_uses_signed_lag_bias():
    attention = LagAwareSoftAttention(2, 1, max_lag=2, top_k=1)
    with torch.no_grad():
        attention.query.weight.zero_()
        attention.query.bias.zero_()
        for layer in (attention.value, attention.output):
            layer.weight.copy_(torch.eye(2))
            layer.bias.zero_()
        attention.lag_bias.weight[3].fill_(10)
    context = torch.tensor([[[1.0, 2.0], [7.0, 8.0]]])
    result = attention(torch.zeros(1, 1, 2), context, torch.tensor([[1]]), torch.tensor([[0, 2]]))
    torch.testing.assert_close(result, context[:, 1:])


def test_chronological_dataset_windows(tmp_path):
    train = SyntheticLaggedStateDataset("train", context_length=16, horizon=4)
    val = SyntheticLaggedStateDataset("val", context_length=16, horizon=4)
    past, future = val[0]
    assert past.shape == (16, 4) and future.shape == (4, 4)
    torch.testing.assert_close(train[-1][1], past[-4:])
    assert train.lags.unique().numel() == 4

    path = tmp_path / "weather.csv"
    path.write_text("date,a,b\n" + "".join(f"t{i},{i},{i + 1}\n" for i in range(100)))
    for split, start in (("train", 8), ("val", 70), ("test", 80)):
        dataset = ETTForecastDataset(path, split=split, context_length=8, horizon=3)
        past, future = dataset[0]
        torch.testing.assert_close(past[:, 0], torch.arange(start - 8, start, dtype=torch.float32))
        assert future[0, 0] == start

    ett_val = ETTForecastDataset(split="val", context_length=16, horizon=4)
    assert ett_val.num_channels == 7
    assert ett_val.target_starts[0] == 12 * 30 * 24
    assert ett_val.target_starts[-1] + 4 == 16 * 30 * 24
def test_experiment_options_and_smoke(tmp_path):
    import csv
    import subprocess
    from pathlib import Path
    import torch
    from state_pretrain.data.dataset import ETTForecastDataset
    from state_pretrain.layers.soft_connection import LagAwareSoftAttention

    layer = LagAwareSoftAttention(4, 1, 2, use_lag_bias=False)
    q = torch.randn(1, 2, 4)
    positions = torch.tensor([[0, 1]])
    before = layer(q, q, positions, positions)
    with torch.no_grad():
        layer.lag_bias.weight.normal_()
    assert torch.equal(before, layer(q, q, positions, positions))

    path = tmp_path / 'data.csv'
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'value'])
        writer.writerows((i, i if i < 70 else 10000) for i in range(100))
    ds = ETTForecastDataset(path, 'val', 4, 2, split_mode='ratio', standardize=True)
    assert torch.allclose(ds.mean, torch.tensor([34.5]))
    assert abs(ds.values[:70].mean().item()) < 1e-6

    output = tmp_path / 'metrics.json'
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / 'state_pretrain/run_experiment.py'), '--dataset', 'synthetic', '--horizons', '12', '--context_len', '16', '--d_model', '8', '--depth', '1', '--pretrain_epochs', '1', '--lp_epochs', '1', '--ft_epochs', '1', '--max_windows', '8', '--batch_size', '8', '--out_json', str(output)], check=True, cwd=root)
    metrics = json.loads(output.read_text())
    assert 'test' in metrics['horizons']['12']
    assert metrics['config']['pretrain_dataset'] == 'synthetic'


def test_experiment_cross_domain_transfer(monkeypatch, tmp_path):
    def dataset(path, split, context_length, horizon, **kwargs):
        channels = {'weather': 21, 'ETTh1': 7}[path.stem]
        data = TensorDataset(torch.randn(4, context_length, channels),
                             torch.randn(4, horizon, channels))
        data.num_channels = channels
        return data

    models = []

    class TrackedStateMTM(StateMTM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.initial_state = {name: value.clone() for name, value in self.state_dict().items()}
            self.training_states = []
            self.fine_tuned_weight = None
            models.append(self)

        def forecast(self, x):
            if torch.is_grad_enabled():
                self.training_states.append((
                    {name: value.clone() for name, value in self.state_dict().items()},
                    {name for name, param in self.named_parameters() if param.requires_grad},
                ))
            elif len(self.training_states) == 2 and self.fine_tuned_weight is None:
                self.fine_tuned_weight = self.frequency_embedding.weight.clone()
            return super().forecast(x)

    monkeypatch.setattr(run_experiment, 'ETTForecastDataset', dataset)
    monkeypatch.setattr(run_experiment, 'StateMTM', TrackedStateMTM)
    output = tmp_path / 'transfer.json'
    monkeypatch.setattr(sys, 'argv', [
        'run_experiment.py', '--pretrain_dataset', 'weather', '--dataset', 'ETTh1',
        '--horizons', '2,3', '--context_len', '8', '--patch_size', '4',
        '--d_model', '8', '--depth', '1', '--ablation', 'shared_private',
        '--pretrain_epochs', '1', '--lp_epochs', '1', '--ft_epochs', '1',
        '--batch_size', '4', '--device', 'cpu', '--out_json', str(output),
    ])
    run_experiment.main()

    source, *targets = models
    assert source.num_channels == 21
    source_state = source.state_dict()
    assert not torch.equal(source_state['frequency_embedding.weight'],
                           source.initial_state['frequency_embedding.weight'])
    assert [model.num_channels for model in targets] == [7, 7]
    for horizon, target in zip((2, 3), targets):
        assert target.forecasting_head.linear.out_features == horizon
        assert target.private_proj is not None
        (lp_state, lp_trainable), (ft_state, ft_trainable) = target.training_states
        for name, value in lp_state.items():
            expected = source_state.get(name)
            if expected is None or expected.shape != value.shape:
                expected = target.initial_state[name]
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
            if name not in lp_trainable:
                torch.testing.assert_close(value, ft_state[name], rtol=0, atol=0)
        assert lp_trainable == {'forecasting_head.linear.weight', 'forecasting_head.linear.bias'}
        assert not torch.equal(lp_state['forecasting_head.linear.weight'],
                               ft_state['forecasting_head.linear.weight'])
        assert ft_trainable == dict(target.named_parameters()).keys()
        assert not torch.equal(ft_state['frequency_embedding.weight'], target.fine_tuned_weight)

    metrics = json.loads(output.read_text())
    assert metrics['config']['pretrain_dataset'] == 'weather'
    assert metrics['config']['dataset'] == 'ETTh1'
    assert set(metrics['horizons']) == {'2', '3'}


def test_experiment_respects_high_channel_batch_size(monkeypatch):
    def dataset(path, split, context_length, horizon, **kwargs):
        data = TensorDataset(torch.randn(16, context_length, 100),
                             torch.randn(16, horizon, 100))
        data.num_channels = 100
        return data

    loaders = []
    original_loader = run_experiment.DataLoader

    def track_loader(*args, **kwargs):
        loader = original_loader(*args, **kwargs)
        loaders.append(loader)
        return loader

    monkeypatch.setattr(run_experiment, 'ETTForecastDataset', dataset)
    monkeypatch.setattr(run_experiment, 'DataLoader', track_loader)
    monkeypatch.setattr(sys, 'argv', [
        'run_experiment.py', '--dataset', 'electricity', '--batch_size', '16',
        '--horizons', '2', '--context_len', '8', '--patch_size', '4',
        '--d_model', '8', '--depth', '1', '--device', 'cpu',
        '--pretrain_epochs', '0', '--lp_epochs', '0', '--ft_epochs', '0',
    ])
    run_experiment.main()

    assert loaders
    assert all(next(iter(loader))[0].shape == (16, 8, 100) for loader in loaders)


def test_synthetic_classification_training():
    from torch.utils.data import DataLoader
    from state_pretrain.data.dataset import SyntheticStateClassificationDataset
    torch.manual_seed(19)
    train = DataLoader(SyntheticStateClassificationDataset(samples=256), batch_size=32, shuffle=True)
    test = SyntheticStateClassificationDataset('test', samples=128)
    model = StateMTM(4, 32, patch_size=4, d_model=16, depth=1, num_classes=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(15):
        for x, y in train:
            optimizer.zero_grad()
            loss = F.cross_entropy(model.classify(x), y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model.classify(test.values).argmax(-1) == test.labels).float().mean()
    assert accuracy > 0.75


@pytest.mark.parametrize("dataset", ["synthetic", "BasicMotions"])
def test_classification_runner_smoke(dataset, tmp_path):
    if dataset == "BasicMotions" and not all(
        (run_classification.DATA_ROOT / dataset / f"{split}.pt").is_file()
        for split in ("train", "test")
    ):
        pytest.skip("BasicMotions dataset is unavailable.")

    output_path = tmp_path / "classification.json"
    completed = subprocess.run([
        sys.executable, str(Path(run_classification.__file__)),
        "--dataset", dataset, "--device", "cpu", "--d_model", "8", "--depth", "1",
        "--patch_size", "9", "--label_fraction", "0.25",
        "--pretrain_epochs", "1", "--lp_epochs", "1", "--ft_epochs", "1",
        "--out_json", str(output_path),
    ], capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stderr
    output = json.loads(output_path.read_text())
    assert output_path.read_text().strip() in completed.stdout
    assert output["best_pretrain_loss"] > 0
    counts = output["sample_counts"]
    assert counts["labeled_train"] == round(counts["train"] * 0.25)
    if dataset == "BasicMotions" and output["validation_source"] == "stratified_holdout":
        assert counts["val"] == round(counts["pretrain"] * 0.2)
        assert counts["pretrain"] == counts["train"] + counts["val"]
    else:
        assert counts["pretrain"] == counts["train"]
    assert set(output["metrics"]) == {"train", "val", "test"}
    for metrics in output["metrics"].values():
        assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
        assert all(0 <= value <= 1 for value in metrics.values())
