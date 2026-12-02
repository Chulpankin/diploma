"""Compare saved U-Net and DeepLabV3+ on the EXACT held-out Hyper-Kvasir test split.

Place next to train_unet.py and train_deeplab.py, then run:
    python compare_segmentation.py --n 8

No retraining. Both best checkpoints are read, never modified.
Only load checkpoints you created yourself (torch.load with weights_only=False).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from train_unet import ROOT, CHECKPOINTS, UNet, get_pairs, fixed_splits
from train_deeplab import DeepLabV3PlusSmall, ImageNetNormalizedDataset

OUTPUT = ROOT / 'results' / 'comparison'


def metrics(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    # Match the smoothed, per-image metric computation used in visualize_unet.py.
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    dice = (2 * intersection + 1e-6) / (pred.sum() + truth.sum() + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return float(dice), float(iou)


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32).copy()
    result[mask] = 0.55 * result[mask] + 0.45 * np.array([255, 30, 50], dtype=np.float32)
    return np.clip(result, 0, 255).astype(np.uint8)


def plot_samples(samples: list[dict], path: Path, title: str) -> None:
    if not samples:
        return
    fig, axes = plt.subplots(len(samples), 6, figsize=(18, 3.0 * len(samples)), squeeze=False)
    for row, s in enumerate(samples):
        panels = [s['image'], s['truth'], s['unet_pred'], s['deeplab_pred'],
                  overlay(s['image'], s['unet_pred']), overlay(s['image'], s['deeplab_pred'])]
        names = ['Original', 'Ground truth', 'U-Net mask', 'DeepLabV3+ mask',
                 f'U-Net overlay | Dice {s["unet_dice"]:.3f}',
                 f'DeepLab overlay | Dice {s["deeplab_dice"]:.3f}']
        for col, (panel, label) in enumerate(zip(panels, names)):
            ax = axes[row, col]
            if col in (1, 2, 3):
                ax.imshow(panel, cmap='gray', vmin=0, vmax=1)
            else:
                ax.imshow(panel)
            ax.set_title(label, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(s['name'][:26], fontsize=8)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def read_best(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing best checkpoint: {path}')
    # Only load files from your own training! Do not use untrusted .pth files.
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if not {'model_state_dict', 'config', 'epoch'} <= ckpt.keys():
        raise ValueError(f'Checkpoint has unexpected structure: {path}')
    return ckpt


def main():
    parser = argparse.ArgumentParser(description='Paired U-Net / DeepLabV3+ segmentation comparison')
    parser.add_argument('--n', type=int, default=8, help='number of examples per figure')
    parser.add_argument('--threshold', type=float, default=0.5, help='binary mask threshold')
    args = parser.parse_args()
    if args.n < 1 or not 0 < args.threshold < 1:
        parser.error('--n must be >= 1; --threshold must be between 0 and 1')

    u_ckpt = read_best(CHECKPOINTS / 'unet_best.pth')
    d_ckpt = read_best(CHECKPOINTS / 'deeplab_best.pth')
    u_config, d_config = u_ckpt['config'], d_ckpt['config']
    size = int(u_config['image_size'])
    if int(d_config['image_size']) != size:
        raise ValueError('Image sizes differ: make comparison at identical resolutions.')
    if int(u_config['seed']) != int(d_config['seed']):
        raise ValueError('Model seeds differ; verify the split and experiment setup first.')

    unet = UNet(base=int(u_config['base'])).eval()
    unet.load_state_dict(u_ckpt['model_state_dict'], strict=True)
    # The checkpoint stores whether ImageNet normalization was used.
    deeplab = DeepLabV3PlusSmall(pretrained=False).eval()
    deeplab.load_state_dict(d_ckpt['model_state_dict'], strict=True)
    pretrained = bool(d_config.get('pretrained', False))
    # These are the exact constants used in train_deeplab.ImageNetNormalizedDataset.
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)

    pairs = get_pairs(download=False)
    # fixed_splits reads the saved manifest, NOT a newly randomized split.
    manifest = ROOT / 'results' / 'unet' / 'split_seed42.csv'
    if not manifest.exists():
        raise FileNotFoundError(f'Saved U-Net split is missing: {manifest}')
    splits = fixed_splits(pairs, int(u_config['seed']))
    test_pairs = splits['test']
    if not test_pairs:
        raise ValueError('Saved test split is empty.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f'U-Net best epoch: {u_ckpt["epoch"]}; DeepLabV3+ best epoch: {d_ckpt["epoch"]}')
    print(f'Exact shared test split: {len(test_pairs)} images | size={size} | threshold={args.threshold}')

    samples = []
    with torch.inference_mode():
        for i, (image_path, mask_path) in enumerate(test_pairs, 1):
            with Image.open(image_path) as im:
                rgb = np.array(im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR))
            with Image.open(mask_path) as ma:
                truth = np.array(ma.convert('L').resize((size, size), Image.Resampling.NEAREST)) > 127
            inp = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            u_pred = (torch.sigmoid(unet(inp))[0, 0].numpy() >= args.threshold)
            d_inp = (inp - mean) / std if pretrained else inp
            d_pred = (torch.sigmoid(deeplab(d_inp))[0, 0].numpy() >= args.threshold)
            u_dice, u_iou = metrics(u_pred, truth)
            d_dice, d_iou = metrics(d_pred, truth)
            samples.append(dict(name=image_path.stem, image=rgb, truth=truth,
                                unet_pred=u_pred, deeplab_pred=d_pred,
                                unet_dice=u_dice, unet_iou=u_iou,
                                deeplab_dice=d_dice, deeplab_iou=d_iou,
                                delta_dice=d_dice-u_dice, delta_iou=d_iou-u_iou))
            if i % 25 == 0 or i == len(test_pairs):
                print(f'Processed {i}/{len(test_pairs)}')

    fieldnames = ['filename', 'unet_dice', 'deeplab_dice', 'delta_dice',
                  'unet_iou', 'deeplab_iou', 'delta_iou']
    with (OUTPUT / 'per_image_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            writer.writerow({'filename': s['name'], **{k: s[k] for k in fieldnames[1:]}})

    plot_samples(samples[:args.n], OUTPUT / 'same_test_examples.png', 'Same test images — U-Net vs DeepLabV3+')
    by_gain = sorted(samples, key=lambda s: s['delta_dice'], reverse=True)
    plot_samples(by_gain[:args.n], OUTPUT / 'deeplab_biggest_improvements.png', 'Largest Dice gains: DeepLabV3+ vs U-Net')
    plot_samples(by_gain[-args.n:][::-1], OUTPUT / 'deeplab_biggest_regressions.png', 'Largest Dice decreases: DeepLabV3+ vs U-Net')
    plot_samples(sorted(samples, key=lambda s: s['unet_dice'])[:args.n],
                 OUTPUT / 'unet_worst_compared.png', 'Worst U-Net cases: does DeepLabV3+ fix them?')

    summary = {
        'n_test': len(samples), 'image_size': size, 'threshold': args.threshold,
        'unet_best_epoch': int(u_ckpt['epoch']), 'deeplab_best_epoch': int(d_ckpt['epoch']),
        'unet_mean_dice': float(np.mean([s['unet_dice'] for s in samples])),
        'deeplab_mean_dice': float(np.mean([s['deeplab_dice'] for s in samples])),
        'unet_mean_iou': float(np.mean([s['unet_iou'] for s in samples])),
        'deeplab_mean_iou': float(np.mean([s['deeplab_iou'] for s in samples])),
        'mean_delta_dice': float(np.mean([s['delta_dice'] for s in samples])),
        'mean_delta_iou': float(np.mean([s['delta_iou'] for s in samples])),
        'deeplab_better_count': sum(s['delta_dice'] > 1e-8 for s in samples),
        'unet_better_count': sum(s['delta_dice'] < -1e-8 for s in samples),
        'approximately_equal_count': sum(abs(s['delta_dice']) <= 1e-8 for s in samples),
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'U-Net:       Dice {summary["unet_mean_dice"]:.4f} | IoU {summary["unet_mean_iou"]:.4f}')
    print(f'DeepLabV3+:  Dice {summary["deeplab_mean_dice"]:.4f} | IoU {summary["deeplab_mean_iou"]:.4f}')
    print(f'DeepLab better: {summary["deeplab_better_count"]}; U-Net better: {summary["unet_better_count"]}; ties: {summary["approximately_equal_count"]}')
    print('Saved comparison to:', OUTPUT)


if __name__ == '__main__':
    main()
