"""Run pre-training and two-stage forecasting experiments."""
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_pretrain.data.dataset import ETTForecastDataset, SyntheticLaggedStateDataset
from state_pretrain.losses.state_losses import AutomaticWeightedLoss, StateConsistencyLoss
from state_pretrain.models.state_mtm import ForecastingHead, StateMTM


DATASET_NAMES = [
    'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'electricity', 'traffic',
    'exchange_rate', 'synthetic',
]


def forecast_dataset(a, horizons, name, split, horizon):
    """Build a chronological split standardized with training statistics."""
    if name == 'synthetic':
        return SyntheticLaggedStateDataset(
            split, a.context_len, horizon, length=max(4096, 10 * max(horizons) + 10),
            seed=a.seed, standardize=True,
        )
    path = Path(__file__).resolve().parents[1] / 'datasets' / (name + '.csv')
    return ETTForecastDataset(
        path, split, a.context_len, horizon,
        split_mode='ett' if name.startswith('ETT') else 'ratio', standardize=True,
    )


def forecast_loader(a, ds, shuffle=False):
    """Apply a fixed stride and an optional uniform window cap to each split."""
    stride = getattr(a, 'stride', 1)
    if stride > 1:
        ds = Subset(ds, range(0, len(ds), stride))
    if a.max_windows is not None and len(ds) > a.max_windows:
        ds = Subset(ds, torch.linspace(0, len(ds) - 1, a.max_windows).long().tolist())
    return DataLoader(ds, batch_size=a.batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate_forecast(net, batches, device):
    """Aggregate errors over all forecast elements in a split."""
    net.eval()
    sq, ab, count = 0., 0., 0
    for x, y in batches:
        error = net.forecast(x.to(device)).float() - y.to(device)
        sq += error.square().sum().item()
        ab += error.abs().sum().item()
        count += error.numel()
    return {'mse': sq / count, 'mae': ab / count}


def train_forecaster(model, training, validation, a, device, autocast, scaler, h):
    """Train the head, fine-tune the model, and restore the best validation checkpoint."""
    best_val, best = float('inf'), copy.deepcopy(model.state_dict())
    for stage, epochs in [('lp', a.lp_epochs), ('ft', a.ft_epochs)]:
        for param in model.parameters():
            param.requires_grad_(stage == 'ft')
<<<<<<< HEAD
        for param in model.forecasting_head.parameters():
            param.requires_grad_(True)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=a.lr)
=======
        head_parameters = list(model.forecasting_head.parameters())
        for parameter in head_parameters:
            parameter.requires_grad_(True)
        groups = [{"params": head_parameters}]
        if stage == 'ft':
            head_ids = {id(parameter) for parameter in head_parameters}
            groups.append({
                "params": [parameter for parameter in model.parameters() if id(parameter) not in head_ids],
                "lr": a.lr * getattr(a, "encoder_lr_scale", 1.0),
            })
        optimizer = torch.optim.AdamW(groups, lr=a.lr)
>>>>>>> e000ef7 (12_4 21:20 V2)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            if epochs and getattr(a, 'cosine_lr', False) else None
        )
        stage_best, stalled = float('inf'), 0
        for epoch in range(epochs):
            model.train(stage == 'ft')
            for x, y in training:
                optimizer.zero_grad()
                with autocast():
                    loss = F.mse_loss(model.forecast(x.to(device)), y.to(device))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            if scheduler is not None:
                scheduler.step()
            val = evaluate_forecast(model, validation, device)['mse']
            if val < best_val:
                best_val, best = val, copy.deepcopy(model.state_dict())
            print(f'horizon {h} {stage} {epoch + 1}: val_mse={val:.6f}', flush=True)
            if val < stage_best:
                stage_best, stalled = val, 0
            else:
                stalled += 1
                if getattr(a, 'patience', 0) and stalled >= a.patience:
                    break
    model.load_state_dict(best)


def forecast_average(results, horizons):
    return {
        split: {
            metric: sum(results[str(h)][split][metric] for h in horizons) / len(horizons)
            for metric in ('mse', 'mae')
        }
        for split in ('train', 'val', 'test')
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='synthetic', choices=DATASET_NAMES)
    p.add_argument('--pretrain_dataset', choices=DATASET_NAMES,
                   help='Dataset for pre-training (defaults to --dataset)')
    p.add_argument('--mode', choices=['mode1', 'mode2'], default='mode2')
    p.add_argument('--ablation', default='full', choices=[
        'full', 'rec_only', 'con_only', 'no_lag_bias', 'no_topk', 'shared_private',
    ])
    for name, default in [('context_len', 96), ('patch_size', 8), ('d_model', 64), ('depth', 2), ('pretrain_epochs', 20), ('lp_epochs', 5), ('ft_epochs', 10), ('batch_size', 64), ('seed', 42)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--horizons', default='96,192,336,720')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--max_windows', type=int)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--out_json', type=Path)
<<<<<<< HEAD
=======
    p.add_argument("--arch", choices=("v1", "v2"), default="v1")
    p.add_argument("--cosine_lr", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--encoder_lr_scale", type=float, default=1.0)
>>>>>>> e000ef7 (12_4 21:20 V2)
    a = p.parse_args()
    a.pretrain_dataset = a.pretrain_dataset or a.dataset
    horizons = [int(h) for h in a.horizons.split(',')]
    if any(h < 1 for h in horizons) or min(a.pretrain_epochs, a.lp_epochs, a.ft_epochs) < 0 or min(a.batch_size, a.stride) < 1 or (a.max_windows is not None and a.max_windows < 1):
        p.error('Horizons, batch size, stride and window cap must be positive; epochs must be nonnegative.')
    torch.manual_seed(a.seed)
    if a.device == 'cpu':
        torch.set_num_threads(2)
    device = torch.device(a.device)

    def build_model(num_channels, horizon):
        return StateMTM(
            num_channels, a.context_len, patch_size=a.patch_size, d_model=a.d_model,
<<<<<<< HEAD
            depth=a.depth, mode=a.mode, horizon=horizon, top_k=None,
=======
            depth=a.depth, mode=a.mode, arch=a.arch, horizon=horizon, top_k=None,
>>>>>>> e000ef7 (12_4 21:20 V2)
            adaptive_topk=a.ablation != 'no_topk',
            use_shared_private=a.ablation == 'shared_private',
            use_lag_bias=a.ablation != 'no_lag_bias',
        ).to(device)

    predata = forecast_dataset(a, horizons, a.pretrain_dataset, 'train', min(horizons))
    preloader = forecast_loader(a, predata, True)
    pretrain_model = build_model(predata.num_channels, horizons[0])
<<<<<<< HEAD
    consistency = StateConsistencyLoss()
=======
    consistency = StateConsistencyLoss(same_state_consistency=(a.arch == "v2"))
>>>>>>> e000ef7 (12_4 21:20 V2)
    weighting = AutomaticWeightedLoss().to(device)
    optimizer = torch.optim.AdamW(list(pretrain_model.parameters()) + list(weighting.parameters()), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, a.pretrain_epochs))
    scaler = torch.amp.GradScaler('cuda', enabled=a.amp and device.type == 'cuda')
    def autocast():
        dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16
        return torch.autocast(device.type, enabled=a.amp, dtype=dtype)

    best_loss, pretrained = float('inf'), copy.deepcopy(pretrain_model.state_dict())
    for epoch in range(a.pretrain_epochs):
        pretrain_model.train()
        total, count = 0., 0
        for x, _ in preloader:
            x = x.to(device)
            optimizer.zero_grad()
            with autocast():
                first, second = pretrain_model(x), pretrain_model(x)
                rec = (F.mse_loss(first.reconstruction, first.targets) + F.mse_loss(second.reconstruction, second.targets)) / 2
                con = consistency(first, second)
                loss = rec if a.ablation == 'rec_only' else con if a.ablation == 'con_only' else weighting(rec, con)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()
        if total / count < best_loss:
            best_loss, pretrained = total / count, copy.deepcopy(pretrain_model.state_dict())
        print(f'pretrain {epoch + 1}: loss={total / count:.6f}', flush=True)

    results = {}
    for h in horizons:
        datasets = {s: forecast_dataset(a, horizons, a.dataset, s, h) for s in ('train', 'val', 'test')}
        if a.pretrain_dataset != a.dataset:
            model = build_model(datasets['train'].num_channels, h)
            target_state = model.state_dict()
            model.load_state_dict({
                name: value for name, value in pretrained.items()
                if name in target_state and value.shape == target_state[name].shape
            }, strict=False)
        else:
            model = pretrain_model
            head_input_dim = model.num_features * model.num_patches * a.d_model
            model.forecasting_head = ForecastingHead(head_input_dim, horizons[0]).to(device)
            model.load_state_dict(pretrained)
            model.forecasting_head = ForecastingHead(head_input_dim, h).to(device)
        batches = {s: forecast_loader(a, ds) for s, ds in datasets.items()}
        training = forecast_loader(a, datasets['train'], True)
        train_forecaster(model, training, batches['val'], a, device, autocast, scaler, h)
        results[str(h)] = {s: evaluate_forecast(model, batches[s], device) for s in batches}
    output = {'config': vars(a) | {'out_json': str(a.out_json) if a.out_json else None}, 'best_pretrain_loss': best_loss if a.pretrain_epochs else None, 'horizons': results, 'average': forecast_average(results, horizons)}
    print(json.dumps(output, indent=2))
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
