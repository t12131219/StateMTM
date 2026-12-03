"""Measure encoder CKA and forecasting capacity and robustness."""

import argparse
import copy
import json
from contextlib import nullcontext
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset, default_collate

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain.data.dataset import ETTForecastDataset
from state_pretrain.models.state_mtm import StateMTM
from state_pretrain.run_classification import DATA_ROOT, channel_stats, load_split, prepare, pretrain


def linear_cka(x, y):
    """Compare centered feature matrices with corresponding rows. Return zero for zero variance."""
    if x.ndim != 2 or y.ndim != 2 or x.size(0) != y.size(0) or x.size(0) < 2:
        raise ValueError("CKA requires two matrices with at least two matching rows.")
    x, y = x.double(), y.double()
    x, y = x - x.mean(dim=0), y - y.mean(dim=0)
    denominator = (x.T @ x).norm() * (y.T @ y).norm()
    if denominator == 0:
        return 0.0
    return ((y.T @ x).square().sum() / denominator).clamp(0, 1).item()


@torch.no_grad()
def encoder_cka(model, batches, device):
    """Measure CKA between outputs of the first and last Transformer layers."""
    model.eval()
    first, last = [], []

    def capture(rows):
        def hook(_layer, _inputs, output):
            rows.append(output.detach().flatten(0, -2).cpu())
        return hook

    handles = [
        model.encoder.layers[0].register_forward_hook(capture(first)),
        model.encoder.layers[-1].register_forward_hook(capture(last)),
    ]
    try:
        for x, _ in batches:
            x = x.to(device)
            visible, _ = model._partition(x, 0)
            model._encode(x, visible)
    finally:
        for handle in handles:
            handle.remove()
    return linear_cka(torch.cat(first), torch.cat(last))


def input_only(batch):
    return (default_collate([x for x, _ in batch]),)


def masked_pretrain(model, dataset, args, device):
    batches = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=input_only)
    pretrain(model, batches, args, device, nullcontext, torch.amp.GradScaler("cuda", enabled=False))


@torch.no_grad()
def split_loss(model, batches, predict, loss_fn, device):
    model.eval()
    total = 0.0
    for x, y in batches:
        total += loss_fn(predict(x.to(device)), y.to(device)).item() * len(x)
    return total / len(batches.dataset)


def fit(model, dataset, method, loss_fn, args, device):
    """Fine-tune an independent copy and select its lowest fitting-split loss."""
    fitted = copy.deepcopy(model)
    predict = getattr(fitted, method)
    batches = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    evaluation = DataLoader(dataset, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(fitted.parameters(), lr=args.lr, weight_decay=0.0)
    best_loss = float("inf")
    best_state = copy.deepcopy(fitted.state_dict())
    for _ in range(args.ft_epochs):
        fitted.train()
        for x, y in batches:
            optimizer.zero_grad()
            loss_fn(predict(x.to(device)), y.to(device)).backward()
            optimizer.step()
        loss = split_loss(fitted, evaluation, predict, loss_fn, device)
        if loss < best_loss:
            best_loss, best_state = loss, copy.deepcopy(fitted.state_dict())
    fitted.load_state_dict(best_state)
    return fitted


@torch.no_grad()
def capacity_robustness(train_model, test_model, train, test, device):
    """Apply ShuffleMTM Appendix C.1 using mean squared errors per target element.

    https://openreview.net/pdf/45e33ec5b8a28b01812e633ee773559357362c8c.pdf#page=15
    """
    train_error = split_loss(train_model, train, train_model.forecast, F.mse_loss, device)
    test_model.eval()
    test_error = generalization_error = w_difference = 0.0
    count = 0
    for x, y in test:
        x, y = x.to(device), y.to(device)
        train_prediction = train_model.forecast(x)
        test_prediction = test_model.forecast(x)
        test_error += (test_prediction - y).square().sum().item()
        generalization_error += (train_prediction - y).square().sum().item()
        w_difference += (train_prediction - test_prediction).square().sum().item()
        count += y.numel()
    return {
        "train_error": train_error,
        "test_error": test_error / count,
        "generalization_error": generalization_error / count,
        "w_difference": w_difference / count,
    }


def cka_change(pretrained, fine_tuned):
    return {
        "pretrained": pretrained,
        "fine_tuned": fine_tuned,
        "abs_delta_cka": abs(fine_tuned - pretrained),
    }


def forecasting_analysis(args, device):
    horizon = 96
    datasets = {}
    for split in ("train", "test"):
        dataset = ETTForecastDataset(split=split, context_length=96, horizon=horizon, standardize=True)
        channels = dataset.num_channels
        if len(dataset) > args.max_windows:
            indices = torch.linspace(0, len(dataset) - 1, args.max_windows).long().tolist()
            dataset = Subset(dataset, indices)
        datasets[split] = dataset
    train, test = datasets["train"], datasets["test"]
    train_batches = DataLoader(train, batch_size=args.batch_size)
    test_batches = DataLoader(test, batch_size=args.batch_size)

    metrics = {}
    for ablation in ("full", args.comparison):
        torch.manual_seed(args.seed)
        print(f"ETTh1 / {ablation}", flush=True)
        model = StateMTM(channels, 96, d_model=args.d_model, mode="mode2", horizon=horizon,
                         use_lag_bias=ablation != "no_lag_bias").to(device)
        pretrain_args = argparse.Namespace(**(vars(args) | {"ablation": ablation}))
        masked_pretrain(model, train, pretrain_args, device)
        train_model = fit(model, train, "forecast", F.mse_loss, args, device)
        test_model = fit(model, test, "forecast", F.mse_loss, args, device)
        metrics[ablation] = capacity_robustness(train_model, test_model, train_batches, test_batches, device)
        if ablation == "full":
            cka = cka_change(encoder_cka(model, test_batches, device),
                             encoder_cka(train_model, test_batches, device))
    return {"dataset": "ETTh1", "horizon": horizon, "cka": cka,
            "capacity_robustness": metrics, "windows": {name: len(ds) for name, ds in datasets.items()}}


def classification_analysis(args, device):
    torch.manual_seed(args.seed)
    print("BasicMotions / full", flush=True)
    name = "BasicMotions"
    train_x, train_y = load_split(name, "train", args.seed)
    test_x, test_y = load_split(name, "test", args.seed)
    classes = train_y.unique()
    stats = channel_stats(train_x)
    patch_size = 8
    train = TensorDataset(prepare(train_x, stats, patch_size), torch.searchsorted(classes, train_y))
    test = TensorDataset(prepare(test_x, stats, patch_size), test_y)
    test_batches = DataLoader(test, batch_size=args.batch_size)
    model = StateMTM(train.tensors[0].size(-1), train.tensors[0].size(1), patch_size=patch_size,
                     d_model=args.d_model, mode="mode2", num_classes=len(classes)).to(device)
    pretrain_args = argparse.Namespace(**(vars(args) | {"ablation": "full"}))
    masked_pretrain(model, train, pretrain_args, device)
    fine_tuned = fit(model, train, "classify", F.cross_entropy, args, device)
    return {"dataset": name, "cka": cka_change(encoder_cka(model, test_batches, device),
                                               encoder_cka(fine_tuned, test_batches, device))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", dest="pretrain_epochs", type=int, default=2,
                        help="Masked pretraining epochs.")
    parser.add_argument("--ft_epochs", type=int, default=2,
                        help="Fine-tuning epochs for each split-specific fit.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_json", type=Path, default=Path("results/mechanisms.json"))
    parser.add_argument("--comparison", choices=("no_lag_bias", "rec_only"), default="no_lag_bias")
    parser.add_argument("--max_windows", type=int, default=256, help="ETTh1 window cap per split.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--d_model", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if args.pretrain_epochs < 0 or min(args.ft_epochs, args.max_windows, args.batch_size, args.d_model) < 1 or not args.lr > 0:
        parser.error("Pretraining epochs must be nonnegative. Other training settings must be positive.")
    if args.out_json.resolve().is_relative_to(DATA_ROOT.resolve()):
        parser.error("--out_json must be outside datasets/.")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    report = {
        "config": vars(args) | {"out_json": str(args.out_json), "mode": "mode2", "depth": 2},
        "forecasting": forecasting_analysis(args, device),
        "classification": classification_analysis(args, device),
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
