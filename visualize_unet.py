import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from train_unet import CHECKPOINTS, DATA, RESULTS, UNet, get_pairs, fixed_splits


def sample_metrics(pred, truth):
    intersection = np.logical_and(pred, truth).sum()
    denom = pred.sum() + truth.sum()
    union = np.logical_or(pred, truth).sum()
    dice = (2 * intersection + 1e-6) / (denom + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return float(dice), float(iou)


def figure_for_samples(samples, output, title):
    n = len(samples)
    if not n:
        return
    fig, axs = plt.subplots(n, 4, figsize=(13, n * 3.1), squeeze=False)
    for row, sample in enumerate(samples):
        img, truth, pred = sample['image'], sample['truth'], sample['pred']
        overlay = img.copy()
        overlay[pred] = overlay[pred] * 0.55 + np.array([255, 30, 50]) * 0.45
        axes = axs[row]
        axes[0].imshow(img)
        axes[1].imshow(truth, cmap='gray', vmin=0, vmax=1)
        axes[2].imshow(pred, cmap='gray', vmin=0, vmax=1)
        axes[3].imshow(overlay.astype(np.uint8))
        axes[0].set_ylabel(sample['name'][:23], fontsize=9)
        for ax, t in zip(axes, ('Original', 'Ground truth', 'U-Net prediction', f'Overlay | Dice {sample["dice"]:.3f}')):
            ax.set_title(t, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(output, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Visualize U-Net prediction on held-out test images')
    ap.add_argument('--n', type=int, default=8, help='number of examples per overview')
    ap.add_argument('--threshold', type=float, default=.5)
    args = ap.parse_args()
    if args.n < 1 or not 0 < args.threshold < 1:
        ap.error('n must be positive; threshold must be between 0 and 1')

    checkpoint_path = CHECKPOINTS / 'unet_best.pth'
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'No checkpoint: {checkpoint_path}')
    # Checkpoint created by our own training script. Only load checkpoints you trust.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    size = int(config['image_size'])
    net = UNet(base=int(config['base']))
    net.load_state_dict(checkpoint['model_state_dict'], strict=True)
    net.eval()
    print(f'Loaded best U-Net from epoch {checkpoint["epoch"]} | size={size}, base={config["base"]}')

    pairs = get_pairs(download=False)
    manifest_path = RESULTS / 'split_seed42.csv'
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing split manifest: {manifest_path}. Do not regenerate the test split.')
    splits = fixed_splits(pairs, int(config['seed']))
    test_pairs = splits['test']
    output_dir = RESULTS / 'visualizations'
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    for index, (im_path, mask_path) in enumerate(test_pairs, start=1):
        with Image.open(im_path) as im:
            rgb = np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)).copy()
        with Image.open(mask_path) as ma:
            truth = np.asarray(ma.convert('L').resize((size, size), Image.Resampling.NEAREST)) > 127
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        with torch.inference_mode():
            probability = torch.sigmoid(net(tensor))[0, 0].numpy()
        pred = probability >= args.threshold
        dice, iou = sample_metrics(pred, truth)
        samples.append({'name': im_path.stem, 'image': rgb, 'truth': truth, 'pred': pred,
                        'dice': dice, 'iou': iou})
        if index % 25 == 0:
            print(f'Processed {index}/{len(test_pairs)} images')

    metrics_file = output_dir / 'per_image_metrics.csv'
    with metrics_file.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'dice', 'iou'])
        writer.writeheader()
        for item in samples:
            writer.writerow({'filename': item['name'], 'dice': item['dice'], 'iou': item['iou']})

    ordered = sorted(samples, key=lambda s: s['dice'])
    figure_for_samples(samples[:args.n], output_dir / 'test_examples.png', 'Test examples (saved split order)')
    figure_for_samples(ordered[:args.n], output_dir / 'worst_examples.png', 'Lowest Dice test examples')
    figure_for_samples(ordered[-args.n:][::-1], output_dir / 'best_examples.png', 'Highest Dice test examples')

    print(f'Test images: {len(samples)}')
    print(f'Mean per-image Dice: {np.mean([s["dice"] for s in samples]):.4f}')
    print(f'Mean per-image IoU: {np.mean([s["iou"] for s in samples]):.4f}')
    print('Files saved to:', output_dir)
    print('Note: figures show 128x128 processed images when model was trained at image-size 128.')


if __name__ == '__main__':
    main()
