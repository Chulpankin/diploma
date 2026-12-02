"""Lightweight DeepLabV3+ (ResNet18 encoder) for Hyper-Kvasir polyp masks.

Uses EXACTLY the saved U-Net split from results/unet/split_seed42.csv.
Does not modify U-Net checkpoints or results.

Quick check (CPU):
    python train_deeplab.py --image-size 128 --batch-size 2 --epochs 1
Continue up to 20 total epochs:
    python train_deeplab.py --image-size 128 --batch-size 2 --epochs 20

Optional ImageNet encoder (may need an internet connection/certificates):
    python train_deeplab.py --image-size 128 --batch-size 2 --epochs 20 --pretrained
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights

# Reuse EXACT dataset, loss, scores, saved split and evaluation as U-Net.
# train_unet.py must be in the same folder.
from train_unet import (ROOT, get_pairs, PolypDataset, epoch_pass, save_atomic,
                        seed_everything)

OUT = ROOT / 'results' / 'deeplab'
CKPTS = ROOT / 'checkpoints'
SPLIT_FILE = ROOT / 'results' / 'unet' / 'split_seed42.csv'
FIELDS = ['epoch', 'train_loss', 'train_dice', 'train_iou', 'val_loss', 'val_dice', 'val_iou']


def load_original_split(pairs):
    """Require exact U-Net split rather than silently creating a different one."""
    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(f'Missing {SPLIT_FILE}. Keep the file from U-Net training.')
    mapping = {image.name: (image, mask) for image, mask in pairs}
    if len(mapping) != len(pairs):
        raise ValueError('Duplicate image filenames in dataset; cannot safely match split.')
    with SPLIT_FILE.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    names = [r['filename'] for r in rows]
    if len(names) != len(set(names)) or set(names) != set(mapping):
        raise ValueError('U-Net split does not match the present dataset.')
    expected = {'train': 800, 'validation': 100, 'test': 100}
    result = {part: [mapping[row['filename']] for row in rows if row['split'] == part]
              for part in expected}
    if {k: len(v) for k, v in result.items()} != expected:
        raise ValueError(f'Unexpected saved split: { {k: len(v) for k,v in result.items()} }')
    return result


def gn(ch):
    return nn.GroupNorm(num_groups=8 if ch % 8 == 0 else 1, num_channels=ch)


class ConvGNReLU(nn.Sequential):
    def __init__(self, c_in, c_out, kernel=3, dilation=1):
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel, padding=(kernel // 2) * dilation,
                      dilation=dilation, bias=False),
            gn(c_out),
            nn.ReLU(inplace=True),
        )


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling with image-level pooling."""
    def __init__(self, in_channels=256, channels=64):
        super().__init__()
        self.branches = nn.ModuleList([
            ConvGNReLU(in_channels, channels, kernel=1),
            ConvGNReLU(in_channels, channels, kernel=3, dilation=3),
            ConvGNReLU(in_channels, channels, kernel=3, dilation=6),
        ])
        self.image_pool = ConvGNReLU(in_channels, channels, kernel=1)
        self.project = ConvGNReLU(channels * 4, channels, kernel=1)

    def forward(self, x):
        pooled = self.image_pool(F.adaptive_avg_pool2d(x, 1))
        pooled = F.interpolate(pooled, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.project(torch.cat([*(branch(x) for branch in self.branches), pooled], dim=1))


class DeepLabV3PlusSmall(nn.Module):
    """DeepLabV3+ decoder, ResNet18 encoder (output stride 16).

    Encoder high-level features: layer3, stride 16, 256 channels.
    Low-level features: layer1, stride 4, 64 channels.
    Uses pretrained ResNet18 weights only when explicitly requested.
    """
    def __init__(self, pretrained=False):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool)
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.aspp = ASPP(256, 64)
        self.low_proj = ConvGNReLU(64, 24, kernel=1)
        self.decoder = nn.Sequential(ConvGNReLU(64 + 24, 64), ConvGNReLU(64, 64))
        self.head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        spatial = x.shape[-2:]
        x = self.stem(x)
        low = self.layer1(x)
        x = self.layer3(self.layer2(low))
        x = self.aspp(x)
        x = F.interpolate(x, size=low.shape[-2:], mode='bilinear', align_corners=False)
        x = self.head(self.decoder(torch.cat((x, self.low_proj(low)), 1)))
        return F.interpolate(x, size=spatial, mode='bilinear', align_corners=False)


class ImageNetNormalizedDataset(torch.utils.data.Dataset):
    """Apply ImageNet normalization to images only when encoder is pretrained."""
    def __init__(self, underlying):
        self.underlying = underlying
        self.mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
        self.std = torch.tensor([.229, .224, .225]).view(3, 1, 1)

    def __len__(self):
        return len(self.underlying)

    def __getitem__(self, i):
        image, mask = self.underlying[i]
        return (image - self.mean) / self.std, mask


def append_row(file, row):
    if not file.exists():
        with file.open('w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    with file.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writerow(row)


def load_trusted_checkpoint(path, device):
    # The checkpoint is locally produced, includes NumPy/Python RNG state.
    # Never load an untrusted checkpoint with weights_only=False.
    return torch.load(path, map_location=device, weights_only=False)


def main():
    parser = argparse.ArgumentParser(description='DeepLabV3+ for polyp segmentation')
    parser.add_argument('--epochs', type=int, default=20, help='TOTAL epochs including resumed ones')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--pretrained', action='store_true', help='download ImageNet ResNet18 weights once')
    parser.add_argument('--download', action='store_true', help='only needed if data are not already present')
    parser.add_argument('--test-only', action='store_true', help='evaluate best model, no training')
    parser.add_argument('--fresh', action='store_true', help='new run, refuses to overwrite existing files')
    args = parser.parse_args()
    if args.image_size < 64 or args.image_size % 16:
        parser.error('--image-size must be >=64 and divisible by 16')
    if args.batch_size < 1 or args.epochs < 1:
        parser.error('--batch-size and --epochs must be >=1')
    if args.lr <= 0:
        parser.error('--lr must be positive')

    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    CKPTS.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = get_pairs(args.download)
    print(f'Found {len(pairs)} pairs', flush=True)
    splits = load_original_split(pairs)
    print('Using exact saved U-Net split:', {k: len(v) for k, v in splits.items()}, flush=True)

    config = {'model': 'DeepLabV3PlusSmall-ResNet18', 'image_size': args.image_size,
              'batch_size': args.batch_size, 'seed': args.seed, 'lr': args.lr,
              'pretrained': args.pretrained}
    last_path = CKPTS / 'deeplab_last.pth'
    best_path = CKPTS / 'deeplab_best.pth'
    history_path = OUT / 'history.csv'
    if args.fresh and any(p.exists() for p in (last_path, best_path, history_path)):
        raise RuntimeError('Move existing DeepLab checkpoints/history away before starting --fresh')

    # On resume do NOT re-download ImageNet weights: checkpoint overwrites them.
    pretrained_init = args.pretrained and not (last_path.exists() or args.test_only)
    net = DeepLabV3PlusSmall(pretrained=pretrained_init).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=3)
    loaders = {}
    for part, items in splits.items():
        ds = PolypDataset(items, args.image_size, augment=(part == 'train'))
        if args.pretrained:
            ds = ImageNetNormalizedDataset(ds)
        loaders[part] = DataLoader(ds, batch_size=args.batch_size, shuffle=(part == 'train'),
                                   num_workers=0, pin_memory=(device.type == 'cuda'))

    start = 1
    best_dice = -1.0
    if last_path.exists() and not args.test_only and not args.fresh:
        ckpt = load_trusted_checkpoint(last_path, device)
        if ckpt['config'] != config:
            raise ValueError(f'Resume args differ: checkpoint={ckpt["config"]}, requested={config}')
        net.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start = int(ckpt['epoch']) + 1
        best_dice = float(ckpt['best_val_dice'])
        random.setstate(ckpt['python_rng'])
        np.random.set_state(ckpt['numpy_rng'])
        torch.set_rng_state(ckpt['torch_rng'].cpu())
        if device.type == 'cuda' and 'cuda_rng' in ckpt:
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        print(f'Resuming at epoch {start}; best val Dice {best_dice:.4f}', flush=True)

    if not args.test_only:
        if start > args.epochs:
            print(f'Already completed {start - 1} epochs. Raise --epochs to continue.', flush=True)
        for epoch in range(start, args.epochs + 1):
            tr = epoch_pass(net, loaders['train'], device, optimizer)
            with torch.inference_mode():
                va = epoch_pass(net, loaders['validation'], device)
            scheduler.step(va['dice'])
            improved = va['dice'] > best_dice
            if improved:
                best_dice = va['dice']
                save_atomic({'model_state_dict': net.state_dict(), 'epoch': epoch,
                             'best_val_dice': best_dice, 'config': config}, best_path)
            append_row(history_path, {'epoch': epoch, 'train_loss': tr['loss'],
                                      'train_dice': tr['dice'], 'train_iou': tr['iou'],
                                      'val_loss': va['loss'], 'val_dice': va['dice'],
                                      'val_iou': va['iou']})
            ckpt_last = {'model_state_dict': net.state_dict(),
                         'optimizer_state_dict': optimizer.state_dict(),
                         'scheduler_state_dict': scheduler.state_dict(),
                         'epoch': epoch, 'best_val_dice': best_dice,
                         'config': config, 'torch_rng': torch.get_rng_state(),
                         'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()}
            if device.type == 'cuda':
                ckpt_last['cuda_rng'] = torch.cuda.get_rng_state_all()
            save_atomic(ckpt_last, last_path)
            print(f'Epoch {epoch:02d}/{args.epochs}: train Dice {tr["dice"]:.4f}, '
                  f'val Dice {va["dice"]:.4f}, val IoU {va["iou"]:.4f}'
                  f'{" | new best" if improved else ""} | saved', flush=True)

    if not best_path.exists():
        raise FileNotFoundError('No best model yet. First finish one training epoch.')
    best = load_trusted_checkpoint(best_path, device)
    if best['config'] != config:
        raise ValueError(f'Best model config differs: {best["config"]}')
    net.load_state_dict(best['model_state_dict'])
    with torch.inference_mode():
        result = epoch_pass(net, loaders['test'], device)
    metrics = {'model': 'DeepLabV3+ (ResNet-18 encoder, stride 16)',
               'best_epoch': best['epoch'], 'best_val_dice': best['best_val_dice'],
               'test': result, 'n_train': len(splits['train']),
               'n_validation': len(splits['validation']), 'n_test': len(splits['test']),
               'config': config}
    (OUT / 'test_metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Test Dice: {result["dice"]:.4f} Test IoU: {result["iou"]:.4f}', flush=True)
    print(f'Files saved to: {CKPTS} and {OUT}', flush=True)


if __name__ == '__main__':
    main()
