"""Run baselines on the shared forecasting and classification tasks."""

import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain import run_classification as classification
from state_pretrain import run_experiment as forecasting
from state_pretrain.models.baselines import (
    PatchTSTBaseline, ShuffleMTMBaseline, SimMTMBaseline, TS2VecBaseline, fit_eval_rbf_kernel_ridge,
)
from state_pretrain.models.state_mtm import StateMTM


MODELS = {
    "patchtst": PatchTSTBaseline,
    "shufflemtm": ShuffleMTMBaseline,
    "simmtm": SimMTMBaseline,
    "ts2vec": TS2VecBaseline,
    "random_init": StateMTM,
}
SPLITS = ("train", "val", "test")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("forecast", "classify"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--pretrain_dataset", help="Defaults to --dataset.")
    parser.add_argument("--label_fraction", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--horizons", default=argparse.SUPPRESS)
    parser.add_argument("--context_len", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max_windows", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 disables).")
    parser.add_argument("--cosine_lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ts2vec_official", action="store_true")
    for name, default in (
        ("patch_size", 8), ("d_model", 64), ("depth", 2), ("n_heads", 4), ("seed", 42),
        ("encode_chunk_size", 4096), ("pretrain_epochs", None), ("lp_epochs", None),
        ("ft_epochs", None), ("batch_size", None),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out_json", type=Path)
    args = parser.parse_args(argv)

    forecast = args.task == "forecast"
    defaults = (
        {"pretrain_epochs": 20, "lp_epochs": 5, "ft_epochs": 10, "batch_size": 64,
         "horizons": "96,192,336,720", "context_len": 96, "max_windows": None}
        if forecast else
        {"pretrain_epochs": 30, "lp_epochs": 10, "ft_epochs": 20, "batch_size": 32,
         "label_fraction": 1.0}
    )
    if args.model == "patchtst":
        defaults["pretrain_epochs"] = 0
    if args.model == "random_init":
        args.pretrain_epochs = 0
        defaults["lp_epochs"] = 0
    if args.ts2vec_official:
        if args.model != "ts2vec" or forecast:
            parser.error("--ts2vec_official requires --task classify --model ts2vec.")
        args.d_model, args.depth = 320, 10
        args.lp_epochs = args.ft_epochs = 0
    for name, default in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, default)
    args.pretrain_dataset = args.pretrain_dataset or args.dataset

    if min(args.patch_size, args.d_model, args.depth, args.batch_size, args.encode_chunk_size) < 1:
        parser.error("Patch size, model width, depth, batch size and chunk size must be positive.")
    if args.model != "ts2vec" and (args.n_heads < 1 or args.d_model % args.n_heads):
        parser.error("--d_model must be a positive multiple of --n_heads.")
    if min(args.pretrain_epochs, args.lp_epochs, args.ft_epochs, args.patience) < 0 or not args.lr > 0 or args.stride < 1:
        parser.error("Epoch counts and patience must be nonnegative. Learning rate and stride must be positive.")
    if args.out_json and args.out_json.resolve().is_relative_to(classification.DATA_ROOT.resolve()):
        parser.error("--out_json must be outside datasets/.")
    if forecast:
        if any(name not in forecasting.DATASET_NAMES for name in (args.dataset, args.pretrain_dataset)):
            parser.error("Forecast datasets must be one of " + ", ".join(forecasting.DATASET_NAMES))
        try:
            horizons = [int(horizon) for horizon in args.horizons.split(",")]
        except ValueError:
            parser.error("--horizons must be a comma-separated list of positive integers.")
        if min(horizons) < 1 or args.context_len < 1 or (args.max_windows is not None and args.max_windows < 1):
            parser.error("Horizons, context length, and window cap must be positive.")
        if args.model == "random_init" and args.context_len % args.patch_size:
            parser.error("--context_len must be divisible by --patch_size for random_init.")
    else:
        if any(name not in classification.DATASET_NAMES for name in (args.dataset, args.pretrain_dataset)):
            parser.error("Classification datasets must be one of " + ", ".join(classification.DATASET_NAMES))
        if not 0 < args.label_fraction <= 1:
            parser.error("--label_fraction must be in (0, 1].")
    return args


def build_model(args, channels, length, device, **heads):
    if args.model == "ts2vec":
        options = {"official_mode": args.ts2vec_official}
    elif args.model == "random_init":
        options = {"patch_size": args.patch_size, "num_heads": args.n_heads}
    else:
        options = {"patch_size": args.patch_size, "n_heads": args.n_heads}
    return MODELS[args.model](
        channels, length, d_model=args.d_model, depth=args.depth,
        encode_chunk_size=args.encode_chunk_size, **options, **heads,
    ).to(device)


def pretrain(model, batches, args, device, autocast, scaler):
    if isinstance(model, ShuffleMTMBaseline) and model.num_patches < 2:
        print("ShuffleMTM pretraining requires at least two patches.", flush=True)
        return None

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs)
    best_loss, best_state = float("inf"), None
    for epoch in range(args.pretrain_epochs):
        total, count = 0.0, 0
        for samples, *_ in batches:
            optimizer.zero_grad()
            with autocast():
                loss = model.pretrain_loss(samples.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(samples)
            count += len(samples)
        scheduler.step()
        mean_loss = total / count
        if mean_loss < best_loss:
            best_loss, best_state = mean_loss, copy.deepcopy(model.state_dict())
        print(f"pretrain {epoch + 1} loss={mean_loss:.6f}", flush=True)
    if best_state is None:
        raise FloatingPointError("Pretraining did not produce a finite loss.")
    model.load_state_dict(best_state)
    return best_loss


def transfer_pretrained(source, target):
    compatible = target.state_dict()
    target.load_state_dict({
        name: param for name, param in source.state_dict().items()
        if not name.startswith(("forecasting_head.", "classification_head."))
        and name in compatible and param.shape == compatible[name].shape
    }, strict=False)


def run_forecast(args, device, autocast, scaler):
    horizons = [int(horizon) for horizon in args.horizons.split(",")]
    best_loss = None
    if args.model != "patchtst" and args.pretrain_epochs:
        source = forecasting.forecast_dataset(args, horizons, args.pretrain_dataset, "train", min(horizons))
        source_model = build_model(args, source.num_channels, args.context_len, device)
        best_loss = pretrain(
            source_model, forecasting.forecast_loader(args, source, shuffle=True),
            args, device, autocast, scaler,
        )

    results = {}
    for horizon in horizons:
        datasets = {
            split: forecasting.forecast_dataset(args, horizons, args.dataset, split, horizon)
            for split in SPLITS
        }
        model = build_model(
            args, datasets["train"].num_channels, args.context_len, device, horizon=horizon,
        )
        if best_loss is not None:
            transfer_pretrained(source_model, model)
        batches = {split: forecasting.forecast_loader(args, data) for split, data in datasets.items()}
        training = forecasting.forecast_loader(args, datasets["train"], shuffle=True)
        forecasting.train_forecaster(model, training, batches["val"], args, device, autocast, scaler, horizon)
        results[str(horizon)] = {
            split: forecasting.evaluate_forecast(model, loader, device) for split, loader in batches.items()
        }
    return {
        "best_pretrain_loss": best_loss,
        "horizons": results,
        "average": forecasting.forecast_average(results, horizons),
    }


def run_classify(args, device, autocast, scaler):
    generator = torch.Generator().manual_seed(args.seed)
    source, classes, splits, labeled, training, evaluation, validation_source = (
        classification.classification_data(args, generator)
    )
    length, channels = splits["train"].tensors[0].shape[1:]
    if args.ts2vec_official:
        length = source.size(1)
    model = build_model(args, channels, length, device, num_classes=None if args.ts2vec_official else len(classes))
    best_loss, pretrain_count = None, 0
    if args.model != "patchtst" and args.pretrain_epochs:
        if args.ts2vec_official and args.pretrain_dataset == args.dataset:
            source = splits["train"].tensors[0][:, :length]
        elif args.pretrain_dataset != args.dataset:
            source, _ = classification.load_split(args.pretrain_dataset, "train", args.seed)
        if not args.ts2vec_official or args.pretrain_dataset != args.dataset:
            source = classification.prepare(
                source, classification.channel_stats(source), 1 if args.ts2vec_official else args.patch_size,
            )
        pretrain_count = len(source)
        source_length, source_channels = source.shape[1:]
        source_model = build_model(args, source_channels, source_length, device)
        batches = DataLoader(TensorDataset(source), batch_size=args.batch_size, shuffle=True)
        best_loss = pretrain(source_model, batches, args, device, autocast, scaler)
        if best_loss is not None:
            transfer_pretrained(source_model, model)

    if args.ts2vec_official:
        metrics, kernel = evaluate_frozen_ts2vec(model, evaluation, labeled, device, length, len(classes))
        extra = {"rbf_kernel": kernel}
    else:
        classification.train_classifier(model, training, evaluation["val"], args, device, autocast, scaler)
        metrics = {split: classification.evaluate(model, batches, device) for split, batches in evaluation.items()}
        extra = {}
    return {
        "best_pretrain_loss": best_loss,
        "validation_source": validation_source,
        "sample_counts": {
            **{split: len(data) for split, data in splits.items()},
            "labeled_train": len(labeled),
            "pretrain": pretrain_count,
        },
        "metrics": metrics,
        **extra,
    }


@torch.inference_mode()
def evaluate_frozen_ts2vec(model, evaluation, labeled, device, length, num_classes):
    model.eval()
    model.requires_grad_(False)
    features, targets = {}, {}
    for split, batches in evaluation.items():
        features[split] = torch.cat([
            model.represent(samples[:, :length].to(device)).cpu() for samples, _ in batches
        ])
        targets[split] = batches.dataset.tensors[1]
    predicted, kernel = fit_eval_rbf_kernel_ridge(
        features["train"][labeled], targets["train"][labeled],
        features["val"], targets["val"], features,
    )
    metrics = {
        split: classification.classification_metrics(
            torch.bincount(num_classes * targets[split] + labels, minlength=num_classes ** 2)
            .reshape(num_classes, num_classes)
        )
        for split, labels in predicted.items()
    }
    return metrics, kernel


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(2)

    def autocast():
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        return torch.autocast(device.type, dtype=dtype, enabled=args.amp)

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    run = run_forecast if args.task == "forecast" else run_classify
    config = vars(args) | {"out_json": str(args.out_json) if args.out_json else None}
    report = json.dumps({"config": config, **run(args, device, autocast, scaler)}, indent=2, allow_nan=False)
    print(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
