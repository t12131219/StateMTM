"""Chronological forecasting windows for synthetic and CSV time series."""

import csv
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset

Split = Literal["train", "val", "test"]
DEFAULT_ETT_PATH = Path(__file__).resolve().parents[2] / "datasets" / "ETTh1.csv"


def _ratio_boundaries(length: int) -> tuple[int, int, int]:
    return length * 7 // 10, length * 8 // 10, length


class _WindowDataset(Dataset[tuple[Tensor, Tensor]]):
    """Keep every forecast target in its split and allow earlier history as context."""

    def __init__(
        self,
        values: Tensor,
        boundaries: tuple[int, int, int],
        split: Split,
        context_length: int,
        horizon: int,
        stride: int,
    ):
        if min(context_length, horizon, stride) < 1:
            raise ValueError("Context length, horizon, and stride must be positive.")
        if split not in ("train", "val", "test"):
            raise ValueError("Expected train, val, or test.")
        split_id = ("train", "val", "test").index(split)
        start = (0, *boundaries)[split_id]
        stop = boundaries[split_id]
        self.target_starts = range(max(start, context_length), stop - horizon + 1, stride)
        if not self.target_starts:
            raise ValueError(f"The {split} split is too short for the requested windows.")
        self.values = values
        self.context_length = context_length
        self.horizon = horizon
        self.num_channels = values.size(1)

    def __len__(self) -> int:
        return len(self.target_starts)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        start = self.target_starts[index]
        return self.values[start - self.context_length:start], self.values[start:start + self.horizon]


class SyntheticLaggedStateDataset(_WindowDataset):
    """Generate delayed channel responses to common oscillations and slow state changes."""

    def __init__(
        self,
        split: Split = "train",
        context_length: int = 64,
        horizon: int = 12,
        num_channels: int = 4,
        length: int = 4096,
        max_lag: int = 12,
        stride: int = 1,
        seed: int = 42,
        standardize: bool = False,
    ):
        if min(length, num_channels) < 1 or max_lag < 0:
            raise ValueError("Length and channels must be positive and max_lag nonnegative.")
        rng = torch.Generator().manual_seed(seed)
        time = torch.arange(-max_lag, length, dtype=torch.float32)
        phase = 2 * torch.pi * torch.rand(4, generator=rng)
        slow = torch.sin(2 * torch.pi * time / 173 + phase[0])
        regime = torch.tanh(3 * torch.sin(2 * torch.pi * time / 257 + phase[1]))
        seasonal = torch.sin(2 * torch.pi * time / 23 + phase[2])
        fast = torch.sin(2 * torch.pi * time / 7 + phase[3])
        latent = 0.6 * slow + 0.4 * regime + (0.8 + 0.3 * slow) * seasonal + 0.25 * fast
        self.lags = torch.linspace(0, max_lag, num_channels).round().long()
        delayed = latent[(torch.arange(length) + max_lag)[:, None] - self.lags]
        gains = 0.7 + 0.6 * torch.rand(num_channels, generator=rng)
        offsets = torch.randn(num_channels, generator=rng) * 0.3
        noise = 0.05 * torch.randn(length, num_channels, generator=rng)
        values = delayed * gains + offsets + noise
        if standardize:
            train = values[:_ratio_boundaries(length)[0]]
            values = (values - train.mean(0)) / train.std(0, unbiased=False).clamp_min(1e-6)
        super().__init__(values, _ratio_boundaries(length), split, context_length, horizon, stride)


class ETTForecastDataset(_WindowDataset):
    """Read numeric channels in CSV order and return windows in original units.

    Full ETT series use 12/4/4 months of 30 days. Shorter or other CSVs use 70/10/20.
    """

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_ETT_PATH,
        split: Split = "train",
        context_length: int = 64,
        horizon: int = 12,
        stride: int = 1,
        split_mode: Literal["ett", "ratio"] | None = None,
        standardize: bool = False,
    ):
        path = Path(csv_path)
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            self.columns = tuple(
                name for name in (reader.fieldnames or ())
                if name.strip().lower() not in {"date", "datetime", "time", "timestamp"}
            )
            if not self.columns:
                raise ValueError(f"No observation columns in {path}.")
            rows = [[float(row[name]) for name in self.columns] for row in reader]
        values = torch.tensor(rows, dtype=torch.float32)
        if not rows or not torch.isfinite(values).all():
            raise ValueError(f"Expected nonempty, finite observations in {path}.")

        boundaries = _ratio_boundaries(len(values))
        stem = path.stem.lower()
        if split_mode not in (None, "ett", "ratio"):
            raise ValueError("Expected ett or ratio split mode.")
        if split_mode == "ett":
            boundaries = (len(values) * 6 // 10, len(values) * 8 // 10, len(values))
        elif split_mode is None and stem in {"etth1", "etth2", "ettm1", "ettm2"}:
            samples_per_month = 30 * 24 * (4 if stem.startswith("ettm") else 1)
            if len(values) >= 20 * samples_per_month:
                boundaries = (12 * samples_per_month, 16 * samples_per_month, 20 * samples_per_month)
        if standardize:
            train = values[:boundaries[0]]
            self.mean = train.mean(0)
            self.std = train.std(0, unbiased=False).clamp_min(1e-6)
            values = (values - self.mean) / self.std
        super().__init__(values, boundaries, split, context_length, horizon, stride)


class SyntheticStateClassificationDataset(Dataset):
    """Independent windows from four oscillatory regimes with delayed channels."""

    def __init__(self, split: Split = 'train', context_length: int = 32,
                 num_channels: int = 4, samples: int = 256, seed: int = 42):
        if split not in ('train', 'val', 'test') or min(context_length, num_channels, samples) < 1:
            raise ValueError('Invalid split or dataset dimensions.')
        generator = torch.Generator().manual_seed(seed + {'train': 0, 'val': 1, 'test': 2}[split])
        self.labels = torch.arange(samples) % 4
        self.labels = self.labels[torch.randperm(samples, generator=generator)]
        time = torch.arange(context_length)[None, :, None] - 2 * torch.arange(num_channels)[None, None, :]
        phase = torch.rand(samples, 1, 1, generator=generator) * 2 * torch.pi
        periods = torch.tensor([5., 8., 13., 21.])[self.labels, None, None]
        self.values = torch.sin(2 * torch.pi * time / periods + phase)
        self.values += 0.05 * torch.randn(samples, context_length, num_channels, generator=generator)
        self.num_channels = num_channels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.values[index], self.labels[index]
