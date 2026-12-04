"""Train and evaluate window reconstruction models for anomaly detection."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain import run_baseline, run_classification
from state_pretrain.models.baselines import (
    PatchTSTBaseline, ShuffleMTMBaseline, SimMTMBaseline, TimesNetADBaseline,
)
from state_pretrain.models.state_mtm import StateMTM


DATASET_RATIOS = {"PSM": 1.0, "MSL": 1.0, "SMAP": 1.0, "SWaT": 1.0, "synthetic": 5.0}
MODELS = {
    "statemtm": StateMTM, "random_init": StateMTM, "patchtst": PatchTSTBaseline,
    "shufflemtm": ShuffleMTMBaseline, "simmtm": SimMTMBaseline, "timesnet": TimesNetADBaseline,
}


def load_data(name, seed, win_size):
    if name == "synthetic":
        rng = np.random.default_rng(seed)
        length = max(200, 4 * win_size)

        def normal():
            phase = np.arange(length)[:, None] * np.array([0.12, 0.19, 0.31])
            return np.sin(phase) + rng.normal(0, 0.08, phase.shape)

        train, test = normal(), normal()
        labels = np.zeros(length, dtype=bool)
        for start in (length // 4, 3 * length // 4):
            end = start + max(2, length // 40)
            labels[start:end] = True
            test[start:end] += rng.normal(4, 0.5, test[start:end].shape)
    else:
        directory = run_classification.DATA_ROOT / "anomaly" / name
        train = np.load(directory / "train.npy")
        test = np.load(directory / "test.npy")
        labels = np.load(directory / "test_label.npy")

    labels = np.asarray(labels).reshape(-1)
    if train.ndim == 1:
        train = train[:, None]
    if test.ndim == 1:
        test = test[:, None]
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
            or not train.shape[1] or min(len(train), len(test)) < win_size):
        raise ValueError("Expected matching [time, channels] arrays with at least one window per split.")
    if len(labels) != len(test) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected one binary label per test timestamp.")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Anomaly data must contain only finite values.")
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    std[std == 0] = 1
    return (
        torch.from_numpy(((train - mean) / std).astype(np.float32)),
        torch.from_numpy(((test - mean) / std).astype(np.float32)),
        labels.astype(bool),
    )


class Windows(Dataset):
    def __init__(self, values, size, step):
        self.values = values
        self.size = size
        last = len(values) - size
        self.starts = list(range(0, last + 1, step))
        if self.starts[-1] != last:
            self.starts.append(last)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return self.values[start:start + self.size], start


def point_adjust(predicted, labels):
    """Mark an entire labeled interval if it contains at least one detection."""
    adjusted = predicted.copy()
    boundaries = np.flatnonzero(np.diff(labels.astype(np.int8), prepend=0, append=0))
    for start, end in boundaries.reshape(-1, 2):
        if predicted[start:end].any():
            adjusted[start:end] = True
    return adjusted


def roc_auc(scores, labels):
    """Compute tie-aware ROC AUC from the ranks of the positive timestamps."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    ranks = np.repeat((starts + 1 + ends) / 2, ends - starts)
    return float((ranks[labels[order]].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def point_metrics(predicted, labels, prefix):
    tp = np.count_nonzero(predicted & labels)
    detections, positives = int(predicted.sum()), int(labels.sum())
    return {
        f"{prefix}_precision": tp / detections if detections else 0.0,
        f"{prefix}_recall": tp / positives if positives else 0.0,
        f"{prefix}_f1": 2 * tp / (detections + positives) if detections + positives else 0.0,
    }


@torch.inference_mode()
def score_timestamps(model, batches, device, autocast):
    model.eval()
    size = batches.dataset.size
    length = len(batches.dataset.values)
    totals, counts = np.zeros(length), np.zeros(length, dtype=np.int64)
    offsets = np.arange(size)
    for samples, starts in batches:
        samples = samples.to(device)
        with autocast():
            recovered = model.reconstruct(samples)
        errors = (recovered.float() - samples).square().mean(dim=-1).cpu().numpy()
        indices = starts.numpy()[:, None] + offsets
        np.add.at(totals, indices, errors)
        np.add.at(counts, indices, 1)
    scores = totals / counts
    if not np.isfinite(scores).all():
        raise FloatingPointError("Reconstruction did not produce finite timestamp scores.")
    return scores


def train_reconstruction(model, batches, args, device, autocast, scaler):
    if not args.ft_epochs:
        return
<<<<<<< HEAD
=======
    reconstruct_options = {}
    mask_ratio = getattr(args, "ad_mask_ratio", 0.0)
    if mask_ratio > 0 and args.model == "statemtm" and args.arch == "v2":
        reconstruct_options["mask_ratio"] = mask_ratio
>>>>>>> e000ef7 (12_4 21:20 V2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.ft_epochs)
    model.train()
    for epoch in range(args.ft_epochs):
        total = 0.0
        for samples, _ in batches:
            samples = samples.to(device)
            optimizer.zero_grad()
            with autocast():
<<<<<<< HEAD
                loss = F.mse_loss(model.reconstruct(samples).float(), samples)
=======
                loss = F.mse_loss(model.reconstruct(samples, **reconstruct_options).float(), samples)
>>>>>>> e000ef7 (12_4 21:20 V2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(samples)
        scheduler.step()
        print(f"reconstruction {epoch + 1} loss={total / len(batches.dataset):.6f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic", choices=DATASET_RATIOS)
    parser.add_argument("--model", default="statemtm", choices=MODELS)
    for name, default in (
        ("win_size", 100), ("step", 100), ("train_step", 10), ("patch_size", 4),
        ("d_model", 64), ("depth", 2), ("pretrain_epochs", 5), ("ft_epochs", 5),
        ("batch_size", 32), ("seed", 42),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--anomaly_ratio", type=float, help="Percentage of training scores above the threshold.")
    parser.add_argument("--out_json", type=Path)
<<<<<<< HEAD
    args = parser.parse_args(argv)
=======
    parser.add_argument("--arch", choices=("v1", "v2"), default="v1")
    parser.add_argument("--ad_mask_ratio", type=float, default=0.0)
    args = parser.parse_args(argv)
    if not 0 <= args.ad_mask_ratio < 1:
        parser.error("--ad_mask_ratio must be in [0, 1).")
>>>>>>> e000ef7 (12_4 21:20 V2)
    if min(args.win_size, args.step, args.train_step, args.patch_size, args.d_model, args.depth, args.batch_size) < 1:
        parser.error("Window size, steps, patch size, width, depth and batch size must be positive.")
    if args.step > args.win_size:
        parser.error("--step must be at most --win_size to score every test timestamp.")
    if args.model != "timesnet" and (args.win_size % args.patch_size or args.d_model % 4):
        parser.error("For patch models, patch size must divide window size and d_model must be a multiple of 4.")
    if min(args.pretrain_epochs, args.ft_epochs) < 0 or not args.lr > 0:
        parser.error("Epoch counts must be nonnegative and learning rate must be positive.")
    if args.anomaly_ratio is None:
        args.anomaly_ratio = DATASET_RATIOS[args.dataset]
    if not 0 <= args.anomaly_ratio <= 100:
        parser.error("--anomaly_ratio must be a percentage between 0 and 100.")
    if args.out_json and args.out_json.resolve().is_relative_to(run_classification.DATA_ROOT.resolve()):
        parser.error("--out_json must be outside datasets/.")
    if args.model in ("patchtst", "random_init", "timesnet"):
        args.pretrain_epochs = 0

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)

    def autocast():
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        return torch.autocast(device.type, dtype=dtype, enabled=args.amp)

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    train, test, labels = load_data(args.dataset, args.seed, args.win_size)
    training = Windows(train, args.win_size, args.train_step)
    batches = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    options = {} if args.model == "timesnet" else {"patch_size": args.patch_size}
<<<<<<< HEAD
=======
    if args.model == "statemtm":
        options["arch"] = args.arch
>>>>>>> e000ef7 (12_4 21:20 V2)
    model = MODELS[args.model](
        train.size(1), args.win_size, d_model=args.d_model, depth=args.depth, **options,
    ).to(device)

    best_loss = None
    if args.pretrain_epochs:
        if args.model == "statemtm":
            pretrain_batches = DataLoader(
                training, batch_size=args.batch_size, shuffle=True,
                collate_fn=lambda items: (torch.stack([samples for samples, _ in items]),),
            )
            best_loss = run_classification.pretrain(
                model, pretrain_batches, argparse.Namespace(**vars(args), ablation="full"),
                device, autocast, scaler,
            )
        else:
            best_loss = run_baseline.pretrain(model, batches, args, device, autocast, scaler)
    train_reconstruction(model, batches, args, device, autocast, scaler)
    train_scores, test_scores = (
        score_timestamps(
            model, DataLoader(Windows(values, args.win_size, args.step), batch_size=args.batch_size),
            device, autocast,
        )
        for values in (train, test)
    )
    threshold = float(np.percentile(train_scores, 100 - args.anomaly_ratio))
    predicted = test_scores > threshold
    report = {
        "config": vars(args) | {"out_json": str(args.out_json) if args.out_json else None},
        "best_pretrain_loss": best_loss,
        "threshold": threshold,
        "num_test_timestamps": len(labels),
        **point_metrics(predicted, labels, "raw"),
        **point_metrics(point_adjust(predicted, labels), labels, "pa"),
        "roc_auc": roc_auc(test_scores, labels),
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(output + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
