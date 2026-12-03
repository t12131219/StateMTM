"""Measure global attention over channel/patch offsets and feature similarity."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from state_pretrain.data.dataset import ETTForecastDataset, SyntheticLaggedStateDataset
from state_pretrain.models.state_mtm import StateMTM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretrain_epochs', type=int, default=2)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out_json', type=Path, default=Path('interpretability.json'))
    args = parser.parse_args()
    if args.pretrain_epochs < 0:
        parser.error('pretrain_epochs must be nonnegative')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    results = {}
    for name, cls in [('synthetic', SyntheticLaggedStateDataset), ('ETTh1', ETTForecastDataset)]:
        train = cls(split='train', context_length=64, horizon=12, standardize=True)
        val = cls(split='val', context_length=64, horizon=12, standardize=True)
        train_loader = DataLoader(Subset(train, range(min(256, len(train)))), batch_size=16, shuffle=True)
        val_loader = DataLoader(Subset(val, range(min(128, len(val)))), batch_size=16)
        model = StateMTM(train.num_channels, 64, patch_size=4, d_model=16, depth=1, mode='mode2').to(device)

        @torch.no_grad()
        def measure():
            model.eval()
            similarity = torch.zeros(3, device=device)
            attention = torch.zeros(train.num_channels, 31, device=device)
            count = 0
            for x, _ in val_loader:
                x = x.to(device)
                visible, _ = model._partition(x, 0)
                encoded, _ = model._encode(x, visible)
                states = model.state_projection(encoded).mean(dim=3)
                trend = states[:, :, :2].mean(dim=2)
                seasonal = states[:, :, 2:4].mean(dim=2)
                frequency = states[:, :, 4]
                similarity += torch.stack([F.cosine_similarity(a, b, dim=-1).mean() for a, b in ((trend, seasonal), (trend, frequency), (seasonal, frequency))]) * len(x)
                layer = model.aggregation
                context = (model.state_projection(encoded).mean(dim=2) + model.channel.weight[None, :, None, :]).flatten(1, 2)
                q = layer.query(model.position.weight)[None].expand(len(x), -1, -1).reshape(len(x), 16, layer.num_heads, layer.head_dim).transpose(1, 2)
                k = layer.key(context).reshape(len(x), -1, layer.num_heads, layer.head_dim).permute(0, 2, 3, 1)
                offsets = torch.arange(16, device=device)[None, :] - torch.arange(16, device=device)[:, None]
                scores = q @ k * layer.head_dim ** -0.5
                scores += layer.lag_bias((offsets + 15).repeat(1, train.num_channels)).permute(2, 0, 1)[None]
                if layer.top_k is not None and layer.top_k < scores.size(-1):
                    values, indices = scores.topk(layer.top_k, dim=-1)
                    scores = torch.full_like(scores, -torch.inf).scatter(-1, indices, values)
                weights = scores.softmax(-1).mean(dim=1).reshape(len(x), 16, train.num_channels, 16)
                for lag in range(-15, 16):
                    mask = offsets == lag
                    attention[:, lag + 15] += (weights * mask[None, :, None, :]).sum(dim=(0, 1, 3))
                count += len(x)
            return {'feature_cosine': dict(zip(['trend_seasonal', 'trend_frequency', 'seasonal_frequency'], (similarity / count).tolist())), 'global_attention_channel_by_offset': (attention / (count * 16)).tolist()}

        before = measure()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(args.pretrain_epochs):
            model.train()
            for x, _ in train_loader:
                optimizer.zero_grad()
                output = model(x.to(device))
                F.mse_loss(output.reconstruction, output.targets).backward()
                optimizer.step()
        results[name] = {'channels': list(getattr(train, 'columns', range(train.num_channels))), 'ground_truth_lags_samples': train.lags.tolist() if name == 'synthetic' else None, 'offsets_patches': list(range(-15, 16)), 'patch_size': 4, 'before': before, 'after': measure()}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
