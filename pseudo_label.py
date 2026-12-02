from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from classification_core import EVAL_TRANSFORM, build_model


class ManifestDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row['image_path']) as im:
            image = EVAL_TRANSFORM(im.convert('RGB'))
        return image, index


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('results/unlabeled/sample_manifest.csv'))
    p.add_argument('--checkpoint', type=Path,
                   default=Path('checkpoints/classification/16_classes/efficientnet_b0/best.pth'))
    p.add_argument('--output-dir', type=Path, default=Path('results/unlabeled/pseudo_labels'))
    p.add_argument('--threshold', type=float, default=0.95)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--audit-per-class', type=int, default=5, help='Sample confident images per predicted class for manual review')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-per-class', type=int, default=0, help='Optional cap on selected pseudo-labels per class; 0 disables cap')
    return p.parse_args()


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Manifest not found: {path}. Run prepare_unlabeled.py first.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'image_path', 'sha256'}.issubset(rows[0]):
        raise ValueError('Expected a non-empty manifest with image_path and sha256 columns')
    for row in rows:
        p = Path(row['image_path'])
        if not p.is_file():
            raise FileNotFoundError(f'Image from manifest is missing: {p}')
    hashes = [r['sha256'] for r in rows]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Duplicate SHA-256 values within the unlabeled sample')
    return rows


def load_model(path, device):
    if not path.is_file():
        raise FileNotFoundError(f'Model checkpoint not found: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    expected = {'model_name', 'classes', 'model_state_dict', 'epoch'}
    if not expected.issubset(checkpoint):
        raise ValueError(f'Checkpoint missing required fields: {expected - set(checkpoint)}')
    if checkpoint['model_name'] != 'EfficientNet-B0':
        raise ValueError(f"Expected EfficientNet-B0, got: {checkpoint['model_name']}")
    classes = checkpoint['classes']
    if not isinstance(classes, (list, tuple)) or len(classes) != 16 or len(set(classes)) != 16:
        raise ValueError('Checkpoint does not contain 16 distinct class names')
    if int(checkpoint.get('image_size', 224)) != 224:
        raise ValueError('Current EVAL_TRANSFORM expects 224x224 images')
    model = build_model('EfficientNet-B0', len(classes), pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    return model, list(classes), checkpoint


def main():
    args = cli()
    if not 0 <= args.threshold <= 1:
        raise ValueError('--threshold must lie between 0 and 1')
    if args.batch_size < 1 or args.audit_per_class < 0 or args.max_per_class < 0:
        raise ValueError('Batch size must be >=1; audit-per-class/max-per-class must be >=0')
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else
                          ('cpu' if args.device == 'auto' else args.device))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but no CUDA GPU is available')
    rows = read_manifest(args.manifest)
    model, classes, checkpoint = load_model(args.checkpoint, device)
    print(f"Loaded {checkpoint['model_name']} epoch {checkpoint['epoch']} | {len(classes)} classes | device={device}", flush=True)
    print(f'Processing {len(rows)} unlabeled images...', flush=True)

    loader = DataLoader(ManifestDataset(rows), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=(device.type == 'cuda'))
    predicted = [None] * len(rows)
    with torch.inference_mode():
        for step, (images, indexes) in enumerate(loader, start=1):
            logits = model(images.to(device))
            probs = logits.softmax(dim=1).cpu().tolist()
            for index, prob in zip(indexes.tolist(), probs):
                best_id = max(range(len(prob)), key=prob.__getitem__)
                probability = prob[best_id]
                entropy = -sum(p * math.log(p) for p in prob if p > 0)
                predicted[index] = {
                    **rows[index],
                    'predicted_class': classes[best_id],
                    'predicted_class_id': best_id,
                    'confidence': round(probability, 8),
                    'entropy': round(entropy, 8),
                    'selected': int(probability >= args.threshold),
                    **{f'prob_{class_name}': round(prob[i], 8) for i, class_name in enumerate(classes)},
                }
            if step % 25 == 0 or step == len(loader):
                print(f'Processed {min(step * args.batch_size, len(rows))}/{len(rows)}', flush=True)

    prob_columns = [f'prob_{c}' for c in classes]
    fields = list(rows[0].keys()) + ['predicted_class', 'predicted_class_id', 'confidence',
                                     'entropy', 'selected'] + prob_columns
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = predicted
    confident = [row for row in all_rows if row['selected']]
    # Capping is optional; do not implicitly alter the distribution of confident candidates.
    if args.max_per_class:
        by_class = {c: [] for c in classes}
        for row in confident:
            by_class[row['predicted_class']].append(row)
        confident = [r for c in classes for r in sorted(by_class[c], key=lambda r: -r['confidence'])[:args.max_per_class]]
    write_csv(args.output_dir / 'all_predictions.csv', all_rows, fields)
    write_csv(args.output_dir / 'confident_candidates.csv', confident, fields)

    rng = random.Random(args.seed)
    audit = []
    for cls in classes:
        examples = [r for r in confident if r['predicted_class'] == cls]
        audit.extend(rng.sample(examples, min(args.audit_per_class, len(examples))))
    audit_fields = ['image_path', 'sha256', 'predicted_class', 'confidence', 'manual_label',
                    'is_correct', 'review_notes']
    audit_rows = [{**r, 'manual_label': '', 'is_correct': '', 'review_notes': ''} for r in audit]
    write_csv(args.output_dir / 'manual_review_sample.csv', audit_rows, audit_fields)

    initial_counts = Counter(row['predicted_class'] for row in all_rows)
    selected_counts = Counter(row['predicted_class'] for row in confident)
    count_fields = ['class_name', 'all_predictions', 'confident_candidates']
    write_csv(args.output_dir / 'class_distribution.csv', [
        {'class_name': c, 'all_predictions': initial_counts[c], 'confident_candidates': selected_counts[c]}
        for c in classes], count_fields)
    summary = {
        'checkpoint': str(args.checkpoint), 'checkpoint_epoch': checkpoint['epoch'],
        'checkpoint_val_macro_f1': checkpoint.get('best_val_macro_f1'),
        'manifest': str(args.manifest), 'images_processed': len(all_rows),
        'threshold': args.threshold, 'above_threshold_before_cap': sum(r['selected'] for r in all_rows),
        'candidates_saved': len(confident), 'max_per_class': args.max_per_class,
        'audit_sample_size': len(audit_rows), 'class_names_in_checkpoint_order': classes,
        'predictions_per_class': dict(initial_counts), 'candidates_per_class': dict(selected_counts),
        'warning': 'Pseudo-label probabilities are model confidence, not verified correctness. '
                   'Manual review and cross-dataset leakage checks are required before retraining.',
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Finished: {len(all_rows)} images, {len(confident)} candidates >= {args.threshold:.2f} (after optional cap)")
    print(f'Outputs: {args.output_dir.resolve()}')
    print('Next: inspect class_distribution.csv and manually review manual_review_sample.csv before retraining.')


if __name__ == '__main__':
    main()
