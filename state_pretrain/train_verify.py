#!/home/fzg/miniconda3/envs/pretrain/bin/python
"""Run two-view pre-training and forecasting fine-tuning on two small samples."""

import argparse
from pathlib import Path
import sys

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain.data.dataset import DEFAULT_ETT_PATH, ETTForecastDataset, SyntheticLaggedStateDataset
from state_pretrain.losses.state_losses import AutomaticWeightedLoss, StateConsistencyLoss
from state_pretrain.models.state_mtm import Mode, StateMTM

Window = tuple[Tensor, Tensor]
CONTEXT = 48
HORIZON = 12


def _loader(dataset: Dataset[Window], limit: int) -> DataLoader[Window]:
    count = min(len(dataset), limit)
    indices = torch.linspace(0, len(dataset) - 1, count, dtype=torch.float64).round().long().tolist()
    return DataLoader(Subset(dataset, indices), batch_size=16)


def _pretrain(
    model: StateMTM, loader: DataLoader[Window], epochs: int, device: torch.device
) -> None:
    consistency = StateConsistencyLoss()
    weighting = AutomaticWeightedLoss().to(device)
    optimizer = torch.optim.AdamW([*model.parameters(), *weighting.parameters()], lr=1e-3)
    model.train()
    for epoch in range(epochs):
        totals = torch.zeros(3, device=device)
        for inputs, _ in loader:
            inputs = inputs.to(device)
            first, second = model(inputs), model(inputs)
            reconstruction = (
                F.mse_loss(first.reconstruction, first.targets)
                + F.mse_loss(second.reconstruction, second.targets)
            ) / 2
            alignment = consistency(first, second)
            loss = weighting(reconstruction, alignment)
            if not torch.isfinite(loss):
                raise RuntimeError("Pre-training produced a non-finite loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss.detach(), reconstruction.detach(), alignment.detach()))
        loss, reconstruction, alignment = (totals / len(loader)).tolist()
        print(
            f"  pretrain {epoch + 1}  loss {loss:.5f}  "
            f"reconstruction MSE {reconstruction:.5f}  consistency {alignment:.5f}"
        )


@torch.no_grad()
def _evaluate(
    model: StateMTM, loader: DataLoader[Window], device: torch.device
) -> tuple[float, float]:
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    count = 0
    for inputs, targets in loader:
        error = model.forecast(inputs.to(device)) - targets.to(device)
        totals += torch.stack((error.square().sum(), error.abs().sum()))
        count += error.numel()
    if not torch.isfinite(totals).all():
        raise RuntimeError("Forecasting produced non-finite metrics.")
    mse, mae = (totals / count).tolist()
    return mse, mae


def _verify(
    name: str,
    datasets: tuple[Dataset[Window], Dataset[Window], Dataset[Window]],
    num_channels: int,
    mode: Mode,
    epochs: int,
    device: torch.device,
) -> None:
    train, val, test = (_loader(dataset, limit) for dataset, limit in zip(datasets, (192, 96, 96)))
    train_shuffled = DataLoader(train.dataset, batch_size=16, shuffle=True)
    model = StateMTM(
        num_channels, CONTEXT, patch_size=8, d_model=16, depth=1, mode=mode, horizon=HORIZON
    ).to(device)
    print(f"{name} ({mode})  forecast windows train={len(train.dataset)} "
          f"val={len(val.dataset)} test={len(test.dataset)}")
    _pretrain(model, train_shuffled, epochs, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_shuffled:
            loss = F.mse_loss(model.forecast(inputs.to(device)), targets.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Fine-tuning produced a non-finite loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_mse, train_mae = _evaluate(model, train, device)
        val_mse, val_mae = _evaluate(model, val, device)
        print(f"  forecast {epoch + 1}  train MSE {train_mse:.5f} MAE {train_mae:.5f}"
              f"  val MSE {val_mse:.5f} MAE {val_mae:.5f}")
    test_mse, test_mae = _evaluate(model, test, device)
    print(f"  test MSE {test_mse:.5f} MAE {test_mae:.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mode1", "mode2"), default="mode2")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per training stage.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_ETT_PATH)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(7)
    torch.set_num_threads(2)
    device = torch.device(args.device)

    synthetic = (
        SyntheticLaggedStateDataset("train", CONTEXT, HORIZON),
        SyntheticLaggedStateDataset("val", CONTEXT, HORIZON),
        SyntheticLaggedStateDataset("test", CONTEXT, HORIZON),
    )
    ett = (
        ETTForecastDataset(args.csv, "train", CONTEXT, HORIZON),
        ETTForecastDataset(args.csv, "val", CONTEXT, HORIZON),
        ETTForecastDataset(args.csv, "test", CONTEXT, HORIZON),
    )
    _verify("Synthetic", synthetic, synthetic[0].num_channels, args.mode, args.epochs, device)
    _verify(args.csv.stem, ett, ett[0].num_channels, args.mode, args.epochs, device)


if __name__ == "__main__":
    main()
