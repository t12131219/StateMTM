import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from state_pretrain.models.baselines import PatchTSTBaseline, ShuffleMTMBaseline, TS2VecBaseline


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("baseline", [PatchTSTBaseline, ShuffleMTMBaseline, TS2VecBaseline])
def test_supervised_shapes(baseline):
    model = baseline(3, 17, d_model=8, depth=1, horizon=5, num_classes=4)
    windows = torch.randn(2, 17, 3)
    forecast, logits = model.forecast(windows), model.classify(windows)
    assert forecast.shape == (2, 5, 3)
    assert logits.shape == (2, 4)
    assert torch.isfinite(forecast).all() and torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "baseline,layer",
    [(ShuffleMTMBaseline, "reconstruction_head"), (TS2VecBaseline, "input_projection")],
)
def test_pretrain_gradients(baseline, layer):
    torch.manual_seed(42)
    model = baseline(3, 16, d_model=8, depth=1, encode_chunk_size=2)
    loss = model.pretrain_loss(torch.randn(3, 16, 3))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    encoder_grads = [param.grad for param in model.encoder.parameters()]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in encoder_grads)
    assert any(grad.abs().sum() > 0 for grad in encoder_grads)
    assert getattr(model, layer).weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.forecasting_head.parameters())


@pytest.mark.parametrize("baseline", [PatchTSTBaseline, ShuffleMTMBaseline, TS2VecBaseline])
def test_electricity_channel_count_chunking(baseline):
    model = baseline(321, 8, d_model=4, depth=1, horizon=3, num_classes=2).eval()
    # Patch encoders flatten batch and channels. TS2Vec projects channels jointly.
    windows = torch.randn(13, 8, 321)
    remainder = 13 * 321 - 4096
    expected = [4096, remainder]
    if baseline is TS2VecBaseline:
        assert model.encode_chunk_size == 4096
        model.encode_chunk_size = 8
        expected = [8, 5]

    chunk_sizes = []
    hook = model.encoder.register_forward_pre_hook(lambda _, inputs: chunk_sizes.append(len(inputs[0])))
    with torch.inference_mode():
        forecast = model.forecast(windows)
        logits = model.classify(windows)
    hook.remove()
    assert chunk_sizes == expected * 2
    assert forecast.shape == (13, 3, 321)
    assert logits.shape == (13, 2)

    model.encode_chunk_size = 13 * 321
    with torch.inference_mode():
        torch.testing.assert_close(forecast, model.forecast(windows))
        torch.testing.assert_close(logits, model.classify(windows))


@pytest.mark.parametrize("task", ["forecast", "classify"])
@pytest.mark.parametrize("model", ["patchtst", "shufflemtm", "ts2vec"])
def test_baseline_cli(tmp_path, task, model):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / task / f"{model}.json"
    task_args = (
        ["--horizons", "3,5", "--context_len", "16", "--max_windows", "8"]
        if task == "forecast" else ["--label_fraction", "0.25"]
    )
    pretrain_epochs = "0" if model == "patchtst" and task == "classify" else "1"
    result = subprocess.run(
        [
            sys.executable, str(root / "state_pretrain/run_baseline.py"),
            "--task", task, "--model", model, "--device", "cpu", "--dataset", "synthetic",
            "--d_model", "8", "--depth", "1", "--batch_size", "32", "--encode_chunk_size", "16",
            "--pretrain_epochs", pretrain_epochs, "--lp_epochs", "1", "--ft_epochs", "1",
            "--amp", "--out_json", str(output), *task_args,
        ],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    report = json.loads(output.read_text())
    assert result.stdout.endswith(output.read_text())
    assert report["config"]["model"] == model
    assert report["config"]["task"] == task
    assert report["config"]["pretrain_dataset"] == "synthetic"
    if model == "patchtst":
        assert report["best_pretrain_loss"] is None
    else:
        assert math.isfinite(report["best_pretrain_loss"])

    if task == "forecast":
        assert set(report) == {"config", "best_pretrain_loss", "horizons", "average"}
        assert set(report["horizons"]) == {"3", "5"}
        for split in ("train", "val", "test"):
            assert set(report["average"][split]) == {"mse", "mae"}
            for metric in ("mse", "mae"):
                values = [report["horizons"][horizon][split][metric] for horizon in ("3", "5")]
                assert all(math.isfinite(value) and value >= 0 for value in values)
                assert report["average"][split][metric] == pytest.approx(sum(values) / 2)
    else:
        assert set(report) == {"config", "best_pretrain_loss", "validation_source", "sample_counts", "metrics"}
        assert report["validation_source"] == "provided"
        assert report["sample_counts"] == {
            "train": 256, "val": 256, "test": 256, "labeled_train": 64,
            "pretrain": 0 if model == "patchtst" else 256,
        }
        assert set(report["metrics"]) == {"train", "val", "test"}
        for scores in report["metrics"].values():
            assert set(scores) == {"accuracy", "precision", "recall", "f1"}
            assert all(0 <= score <= 1 for score in scores.values())
