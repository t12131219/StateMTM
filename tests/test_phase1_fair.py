import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from state_pretrain.models.baselines import (
    PatchTSTBaseline, ShuffleMTMBaseline, SimMTMBaseline, TimesNetADBaseline, TS2VecBaseline,
    fit_eval_rbf_kernel_ridge,
)
from state_pretrain.models.state_mtm import StateMTM
from state_pretrain import run_anomaly, run_baseline, run_experiment


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("model_class", [
    StateMTM, PatchTSTBaseline, ShuffleMTMBaseline, SimMTMBaseline, TimesNetADBaseline,
])
def test_reconstruct(model_class):
    length = 16 if model_class is StateMTM else 17
    model = model_class(3, length, d_model=8, depth=1).eval()
    samples = torch.randn(2, length, 3)
    shift = torch.tensor([10., -20., 30.])
    recovered = model.reconstruct(samples)
    assert recovered.shape == samples.shape
    assert torch.isfinite(recovered).all()
    torch.testing.assert_close(model.reconstruct(samples + shift), recovered + shift)
    recovered.square().mean().backward()
    head = model.decoder[-1] if model_class is StateMTM else model.reconstruction_head
    assert torch.isfinite(head.weight.grad).all()
    assert head.weight.grad.abs().sum() > 0


def test_simmtm_pretrain_and_heads():
    model = SimMTMBaseline(3, 17, d_model=8, depth=1, encode_chunk_size=2, num_classes=4, horizon=5)
    x = torch.randn(3, 17, 3)
    loss = model.pretrain_loss(x)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.patch_embedding.weight.grad.abs().sum() > 0
    assert model.reconstruction_head.weight.grad.abs().sum() > 0
    assert model.forecast(x).shape == (3, 5, 3)
    assert model.classify(x).shape == (3, 4)


def test_timesnet_inception_gradients():
    model = TimesNetADBaseline(2, 17, d_model=8, depth=2)
    x = torch.randn(2, 17, 2)
    (model.reconstruct(x) - x).square().mean().backward()
    for block in model.blocks:
        assert block.top_k == 3
        for inception in (block.convolutions[0], block.convolutions[2]):
            assert all(branch.weight.grad.abs().sum() > 0 for branch in inception.branches)


def test_official_ts2vec_frozen_rbf(tmp_path, monkeypatch):
    model = TS2VecBaseline(3, 17, official_mode=True).eval()
    assert [block.convolutions[0].dilation[0] for block in model.encoder] == [2 ** i for i in range(10)]
    x = torch.randn(4, 17, 3)
    with torch.inference_mode():
        representation = model.represent(x)
    assert representation.shape == (4, 320) and not representation.requires_grad
    labels = torch.tensor([2, 5, 7, 9])
    predicted, params = fit_eval_rbf_kernel_ridge(
        representation, labels, representation, labels, {"test": representation},
    )
    torch.testing.assert_close(predicted["test"], labels)
    assert params["C"] > 0 and params["gamma"] > 0

    original = TS2VecBaseline.represent

    def frozen_represent(self, samples):
        assert not self.training and not any(p.requires_grad for p in self.parameters())
        return original(self, samples)

    monkeypatch.setattr(TS2VecBaseline, "represent", frozen_represent)
    path = tmp_path / "official.json"
    run_baseline.main([
        "--task", "classify", "--model", "ts2vec", "--ts2vec_official", "--device", "cpu",
        "--pretrain_epochs", "1", "--label_fraction", "0.25", "--batch_size", "64",
        "--out_json", str(path),
    ])
    report = json.loads(path.read_text())
    assert report["config"]["d_model"] == 320
    assert report["config"]["lp_epochs"] == report["config"]["ft_epochs"] == 0
    assert math.isfinite(report["best_pretrain_loss"])
    assert report["sample_counts"]["labeled_train"] == 64
    assert 0 <= report["metrics"]["test"]["accuracy"] <= 1
    assert set(report["rbf_kernel"]) == {"C", "gamma"}


@pytest.mark.parametrize("task", ["forecast", "classify"])
def test_random_init(tmp_path, task):
    path = tmp_path / f"{task}.json"
    task_args = (
        ["--horizons", "3", "--context_len", "16", "--stride", "4", "--max_windows", "8"]
        if task == "forecast" else ["--label_fraction", "0.25"]
    )
    run_baseline.main([
        "--task", task, "--model", "random_init", "--device", "cpu", "--d_model", "8",
        "--depth", "1", "--pretrain_epochs", "2", "--ft_epochs", "2",
        "--out_json", str(path), *task_args,
    ])
    report = json.loads(path.read_text())
    assert report["config"]["pretrain_epochs"] == report["config"]["lp_epochs"] == 0
    assert report["config"]["cosine_lr"] and report["config"]["patience"] == 5
    assert report["best_pretrain_loss"] is None
    assert ("horizons" if task == "forecast" else "metrics") in report


def test_forecast_stride_and_window_cap():
    args = SimpleNamespace(stride=3, max_windows=4, batch_size=8)
    loader = run_experiment.forecast_loader(args, list(range(20)))
    assert list(loader)[0].tolist() == [0, 6, 12, 18]


def test_anomaly_metrics():
    labels = np.array([False, True, True, False, True, False])
    scores = np.array([0., 0.5, 1., 0.5, 0.25, 0.])
    scores_before = scores.copy()
    predicted = scores > 0.75
    adjusted = run_anomaly.point_adjust(predicted, labels)
    np.testing.assert_array_equal(adjusted, [False, True, True, False, False, False])
    assert run_anomaly.point_metrics(predicted, labels, "raw")["raw_recall"] == pytest.approx(1 / 3)
    assert run_anomaly.point_metrics(adjusted, labels, "pa")["pa_recall"] == pytest.approx(2 / 3)
    assert run_anomaly.roc_auc(scores, labels) == pytest.approx(7.5 / 9)
    np.testing.assert_array_equal(scores, scores_before)


@pytest.mark.parametrize("model", ["statemtm", "simmtm", "timesnet"])
def test_anomaly_smoke(tmp_path, model):
    path = tmp_path / f"{model}.json"
    report = run_anomaly.main([
        "--model", model, "--dataset", "synthetic", "--device", "cpu", "--d_model", "8",
        "--depth", "1", "--win_size", "20", "--step", "13", "--train_step", "10",
        "--pretrain_epochs", "1", "--ft_epochs", "1", "--batch_size", "8",
        "--amp", "--out_json", str(path),
    ])
    assert json.loads(path.read_text()) == report
    assert report["num_test_timestamps"] == 200
    assert report["config"]["anomaly_ratio"] == 5
    assert math.isfinite(report["threshold"])
    if model != "timesnet":
        assert math.isfinite(report["best_pretrain_loss"])
    for metric in ("precision", "recall", "f1"):
        assert 0 <= report[f"raw_{metric}"] <= report[f"pa_{metric}"] <= 1
    assert 0 <= report["roc_auc"] <= 1
