"""Run masked pretraining, linear probing, and fine-tuning for classification."""

import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain.data.dataset import SyntheticStateClassificationDataset
from state_pretrain.losses.state_losses import AutomaticWeightedLoss, StateConsistencyLoss
from state_pretrain.models.state_mtm import StateMTM


DATA_ROOT = Path(__file__).resolve().parents[1] / "datasets"
DATASET_NAMES = ("synthetic", "BasicMotions", "NATOPS", "Epilepsy", "Heartbeat", "SelfRegulationSCP1")


def load_split(name: str, split: str, seed: int) -> tuple[Tensor, Tensor]:
    if name == "synthetic":
        dataset = SyntheticStateClassificationDataset(split, seed=seed)
        return dataset.values, dataset.labels
    path = DATA_ROOT / name / f"{split}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    samples, labels = data["samples"], data["labels"]
    if samples.ndim != 3 or min(samples.shape) < 1 or labels.shape != (len(samples),):
        raise ValueError(f"{path} must contain nonempty [N, C, L] samples and [N] labels.")
    return samples.transpose(1, 2).float(), labels


def stratified_indices(
    labels: Tensor, fraction: float, generator: torch.Generator, *, holdout: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return a stratified selection and its complement."""
    _, groups, counts = labels.unique(return_inverse=True, return_counts=True)
    target = round(len(labels) * fraction)
    num_classes = len(counts)
    if holdout and (target < num_classes or target > len(labels) - num_classes or counts.min() < 2):
        return torch.empty(0, dtype=torch.long), torch.arange(len(labels))

    limits = counts - int(holdout)
    target = max(num_classes, target)
    quotas = counts * (target / len(labels))
    allocated = torch.minimum(quotas.floor().long().clamp_min(1), limits)
    delta = target - int(allocated.sum())
    for _ in range(abs(delta)):
        if delta > 0:
            available = allocated < limits
            chosen = (quotas - allocated).masked_fill(~available, -torch.inf).argmax()
            allocated[chosen] += 1
        else:
            available = allocated > 1
            chosen = (allocated - quotas).masked_fill(~available, -torch.inf).argmax()
            allocated[chosen] -= 1

    selected = torch.zeros(len(labels), dtype=torch.bool)
    for group, count in enumerate(allocated.tolist()):
        members = torch.where(groups == group)[0]
        chosen = members[torch.randperm(len(members), generator=generator)[:count]]
        selected[chosen] = True
    return torch.where(selected)[0], torch.where(~selected)[0]


def channel_stats(samples: Tensor) -> tuple[Tensor, Tensor]:
    std, mean = torch.std_mean(samples, dim=(0, 1), correction=0)
    return mean, std.clamp_min(1e-6)


def prepare(samples: Tensor, stats: tuple[Tensor, Tensor], patch_size: int) -> Tensor:
    mean, std = stats
    return F.pad((samples - mean) / std, (0, 0, 0, -samples.size(1) % patch_size))


def classification_metrics(confusion: Tensor) -> dict[str, float]:
    true_positive = confusion.diag()
    predicted = confusion.sum(dim=0)
    actual = confusion.sum(dim=1)
    return {
        "accuracy": (true_positive.sum() / confusion.sum()).item(),
        "precision": (true_positive / predicted.clamp_min(1)).mean().item(),
        "recall": (true_positive / actual.clamp_min(1)).mean().item(),
        "f1": (2 * true_positive / (predicted + actual).clamp_min(1)).mean().item(),
    }


@torch.inference_mode()
def evaluate(model, batches: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
<<<<<<< HEAD
    head = model.classification_head
    num_classes = (head if isinstance(head, torch.nn.Linear) else head.output).out_features
=======
    if getattr(model, "arch", "v1") == "v2":
        num_classes = model.v2_classification_head[-1].out_features
    else:
        head = model.classification_head
        num_classes = (head if isinstance(head, torch.nn.Linear) else head.output).out_features
>>>>>>> e000ef7 (12_4 21:20 V2)
    confusion = torch.zeros(num_classes * num_classes, dtype=torch.long)
    for samples, labels in batches:
        predicted = model.classify(samples.to(device)).argmax(dim=1).cpu()
        confusion += torch.bincount(num_classes * labels + predicted, minlength=confusion.numel())
    return classification_metrics(confusion.reshape(num_classes, num_classes))


def pretrain(model, batches, args, device, autocast, scaler):
    if not args.pretrain_epochs:
        return None
    reconstruct = model.num_patches > 1 and args.ablation != "con_only"
    contrast = args.ablation != "rec_only"
    if model.num_patches == 1:
        print("Pretraining with one patch has no masked reconstruction targets.", flush=True)
        if not contrast:
            return None

    model.train()
<<<<<<< HEAD
    consistency = StateConsistencyLoss()
=======
    consistency = StateConsistencyLoss(same_state_consistency=(getattr(args, "arch", "v1") == "v2"))
>>>>>>> e000ef7 (12_4 21:20 V2)
    weighting = AutomaticWeightedLoss().to(device) if reconstruct and contrast else None
    parameters = list(model.parameters())
    if weighting is not None:
        parameters += list(weighting.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs)
    best_loss, best_state = float("inf"), copy.deepcopy(model.state_dict())
    for epoch in range(args.pretrain_epochs):
        total = 0.0
        for (samples,) in batches:
            samples = samples.to(device)
            optimizer.zero_grad()
            with autocast():
                first, second = model(samples), model(samples)
                losses = []
                if reconstruct:
                    losses.append((
                        F.mse_loss(first.reconstruction, first.targets)
                        + F.mse_loss(second.reconstruction, second.targets)
                    ) / 2)
                if contrast:
                    losses.append(consistency(first, second))
                loss = weighting(*losses) if weighting is not None else losses[0]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(samples)
        scheduler.step()
        mean_loss = total / len(batches.dataset)
        if mean_loss < best_loss:
            best_loss, best_state = mean_loss, copy.deepcopy(model.state_dict())
        print(f"pretrain {epoch + 1} loss={mean_loss:.6f}", flush=True)
    model.load_state_dict(best_state)
    return best_loss


def train_classifier(model, training, validation, args, device, autocast, scaler):
    best_accuracy, best_state = -1.0, copy.deepcopy(model.state_dict())
    for stage, epochs in (("lp", args.lp_epochs), ("ft", args.ft_epochs)):
        if not epochs:
            continue
        fine_tune = stage == "ft"
        model.requires_grad_(fine_tune)
<<<<<<< HEAD
        model.classification_head.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.lr,
        )
=======
        if getattr(model, "arch", "v1") == "v2":
            head_parameters = list(model.v2_classification_head.parameters())
            head_parameters += list(model.v2_classification_pool.parameters())
        else:
            head_parameters = list(model.classification_head.parameters())
        for parameter in head_parameters:
            parameter.requires_grad_(True)
        groups = [{"params": head_parameters}]
        if fine_tune:
            head_ids = {id(parameter) for parameter in head_parameters}
            groups.append({
                "params": [parameter for parameter in model.parameters() if id(parameter) not in head_ids],
                "lr": args.lr * getattr(args, "encoder_lr_scale", 1.0),
            })
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
>>>>>>> e000ef7 (12_4 21:20 V2)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            if getattr(args, "cosine_lr", False) else None
        )
        stage_best, stalled = -1.0, 0
        for epoch in range(epochs):
            model.train(fine_tune)
            for samples, labels in training:
                optimizer.zero_grad()
                with autocast():
                    loss = F.cross_entropy(model.classify(samples.to(device)), labels.to(device))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            if scheduler is not None:
                scheduler.step()
            accuracy = evaluate(model, validation, device)["accuracy"]
            if accuracy > best_accuracy:
                best_accuracy, best_state = accuracy, copy.deepcopy(model.state_dict())
            print(f"{stage} {epoch + 1} val_accuracy={accuracy:.6f}", flush=True)
            if accuracy > stage_best:
                stage_best, stalled = accuracy, 0
            else:
                stalled += 1
                if getattr(args, "patience", 0) and stalled >= args.patience:
                    break
        model.load_state_dict(best_state)


def classification_data(args, generator):
    """Prepare the shared splits, labeled budget, and supervised loaders."""
    train_samples, train_labels = load_split(args.dataset, "train", args.seed)
    train = train_samples, train_labels
    validation_source = "provided"
    if args.dataset == "synthetic" or (DATA_ROOT / args.dataset / "val.pt").is_file():
        val = load_split(args.dataset, "val", args.seed)
    else:
        val_indices, train_indices = stratified_indices(train_labels, 0.2, generator, holdout=True)
        if len(val_indices):
            train = train_samples[train_indices], train_labels[train_indices]
            val = train_samples[val_indices], train_labels[val_indices]
            validation_source = "stratified_holdout"
        else:
            val = train
            validation_source = "train"
    test = load_split(args.dataset, "test", args.seed)

    # Fit before padding and before applying the supervised label budget.
    stats = channel_stats(train[0])
    classes = train_labels.unique()
    splits = {}
    for split, (samples, labels) in (("train", train), ("val", val), ("test", test)):
        if samples.shape[1:] != train_samples.shape[1:]:
            raise ValueError(f"{split} sample dimensions must match the training split.")
        if not torch.isin(labels, classes).all():
            raise ValueError(f"{split} contains labels absent from the training split.")
        splits[split] = TensorDataset(prepare(samples, stats, args.patch_size), torch.searchsorted(classes, labels))

    train_data = splits["train"]
    labeled, _ = stratified_indices(train_data.tensors[1], args.label_fraction, generator)
    training = DataLoader(torch.utils.data.Subset(train_data, labeled.tolist()), batch_size=args.batch_size, shuffle=True)
    evaluation = {split: DataLoader(data, batch_size=args.batch_size) for split, data in splits.items()}

    return train_samples, classes, splits, labeled, training, evaluation, validation_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic", choices=DATASET_NAMES)
    parser.add_argument("--pretrain_dataset", choices=DATASET_NAMES, help="Defaults to --dataset.")
    parser.add_argument("--mode", default="mode2", choices=("mode1", "mode2"))
    parser.add_argument("--ablation", default="full", choices=(
        "full", "rec_only", "con_only", "shared_private", "no_lag_bias", "no_topk",
    ))
    parser.add_argument("--label_fraction", type=float, default=1.0)
    for name, default in (
        ("patch_size", 8), ("d_model", 64), ("depth", 2), ("pretrain_epochs", 30),
        ("lp_epochs", 10), ("ft_epochs", 20), ("batch_size", 32), ("seed", 42),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out_json", type=Path)
<<<<<<< HEAD
=======
    parser.add_argument("--arch", choices=("v1", "v2"), default="v1")
    parser.add_argument("--cosine_lr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--encoder_lr_scale", type=float, default=1.0)
>>>>>>> e000ef7 (12_4 21:20 V2)
    args = parser.parse_args(argv)
    args.pretrain_dataset = args.pretrain_dataset or args.dataset
    if not 0 < args.label_fraction <= 1:
        parser.error("--label_fraction must be in (0, 1].")
    if min(args.patch_size, args.depth, args.batch_size) < 1 or args.d_model < 4 or args.d_model % 4:
        parser.error("Patch size, depth and batch size must be positive. d_model must be a positive multiple of 4.")
    if min(args.pretrain_epochs, args.lp_epochs, args.ft_epochs) < 0 or not args.lr > 0:
        parser.error("Epoch counts must be nonnegative and the learning rate must be positive.")
    if args.out_json and args.out_json.resolve().is_relative_to(DATA_ROOT.resolve()):
        parser.error("--out_json must be outside datasets/.")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(2)

    def autocast():
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        return torch.autocast(device.type, dtype=dtype, enabled=args.amp)

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    train_samples, classes, splits, labeled, training, evaluation, validation_source = classification_data(
        args, generator,
    )

    def build_model(samples, num_classes=None):
        length, channels = samples.shape[1:]
        return StateMTM(
            channels, length, patch_size=args.patch_size, d_model=args.d_model,
<<<<<<< HEAD
            depth=args.depth, mode=args.mode, num_classes=num_classes,
=======
            depth=args.depth, mode=args.mode, arch=args.arch, num_classes=num_classes,
>>>>>>> e000ef7 (12_4 21:20 V2)
            mask_ratio=0.4 if length > args.patch_size else 0.0,
            adaptive_topk=args.ablation != "no_topk",
            use_shared_private=args.ablation == "shared_private",
            use_lag_bias=args.ablation != "no_lag_bias",
        ).to(device)

    model = build_model(splits["train"].tensors[0], len(classes))
    best_loss, pretrain_count = None, 0
    if args.pretrain_epochs:
        source = train_samples
        if args.pretrain_dataset != args.dataset:
            source, _ = load_split(args.pretrain_dataset, "train", args.seed)
        pretrain_count = len(source)
        source = prepare(source, channel_stats(source), args.patch_size)
        pretrain_batches = DataLoader(TensorDataset(source), batch_size=args.batch_size, shuffle=True)
        source_model = build_model(source)
        best_loss = pretrain(source_model, pretrain_batches, args, device, autocast, scaler)
        if best_loss is not None:
            target = model.state_dict()
            model.load_state_dict({
                name: value for name, value in source_model.state_dict().items()
                if name in target and value.shape == target[name].shape
            }, strict=False)

    train_classifier(model, training, evaluation["val"], args, device, autocast, scaler)
    output = {
        "config": vars(args) | {"out_json": str(args.out_json) if args.out_json else None},
        "best_pretrain_loss": best_loss,
        "validation_source": validation_source,
        "sample_counts": {
            **{split: len(data) for split, data in splits.items()},
            "labeled_train": len(labeled),
            "pretrain": pretrain_count,
        },
        "metrics": {split: evaluate(model, batches, device) for split, batches in evaluation.items()},
    }
    report = json.dumps(output, indent=2, allow_nan=False)
    print(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
