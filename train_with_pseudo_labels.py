from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from classification_core import (
    EVAL_TRANSFORM, TRAIN_TRANSFORM, build_data, build_model, set_seed,
)

BASE = Path('checkpoints/classification/16_classes/efficientnet_b0/best.pth')
OUTPUTS = Path('results/classification/16_classes/pseudo_finetuning')
CKPTS = Path('checkpoints/classification/16_classes/pseudo_finetuning')
SOURCES = {
    'full': Path('results/unlabeled/leakage_check/confident_no_overlap.csv'),
    'capped': Path('results/unlabeled/leakage_check/capped_no_overlap.csv'),
}
REVIEW = Path('results/unlabeled/pseudo_audit/manual_review_working.csv')
LEAKAGE_REPORT = Path('results/unlabeled/leakage_check/leakage_summary.json')
AUDIT_REPORT = Path('results/unlabeled/pseudo_audit/audit_summary.json')


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Not found: {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save_checkpoint(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def resolve_image(row):
    raw = str(row.get('image_path', '')).strip()
    p = Path(raw)
    if p.is_file():
        return p
    fallback = Path('data/unlabeled_sample') / Path(raw.replace('\\', '/')).name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing pseudo-labeled image: {raw}')


def flag(value):
    x = str(value or '').strip().lower()
    if x in {'1', 'true', 'yes', 'y', 'да', 'верно', 'correct'}:
        return True
    if x in {'0', 'false', 'no', 'n', 'нет', 'неверно', 'incorrect'}:
        return False
    return None


def validate_reviews(classes, manual_rows):
    checked, good, bad, inconsistent = 0, 0, 0, []
    class_set = set(classes)
    for r in manual_rows:
        label = str(r.get('manual_label', '')).strip()
        predicted = str(r.get('predicted_class', '')).strip()
        f = flag(r.get('is_correct'))
        if label in class_set:
            implied = (label == predicted)
            if f is not None and f != implied:
                inconsistent.append(r.get('sha256', ''))
            f = implied if f is None else f
        elif label and label not in {'unknown', 'uncertain', 'неизвестно', 'сомнительно'}:
            inconsistent.append(r.get('sha256', ''))
        if f is not None:
            checked += 1
            good += int(f)
            bad += int(not f)
    return {'reviewed': checked, 'correct': good, 'incorrect': bad,
            'accuracy_on_reviewed': good / checked if checked else None,
            'inconsistent': inconsistent}


class LabeledPlusPseudo(Dataset):
    def __init__(self, base_dataset, pseudo, transform=TRAIN_TRANSFORM):
        self.base = base_dataset
        self.pseudo = pseudo
        self.transform = transform

    def __len__(self):
        return len(self.base) + len(self.pseudo)

    def __getitem__(self, idx):
        if idx < len(self.base):
            x, y = self.base[idx]
            return x, int(y), 1.0
        p, y, weight = self.pseudo[idx - len(self.base)]
        with Image.open(p) as image:
            x = self.transform(image.convert('RGB'))
        return x, y, weight


def epoch_metrics(model, loader, loss_fn, device, optimizer=None, detailed=False):
    train = optimizer is not None
    model.train(train)
    all_true, all_pred = [], []
    total_loss, total = 0.0, 0
    for batch in loader:
        if len(batch) == 3:
            x, y, sample_weights = batch
            sample_weights = sample_weights.to(device=device, dtype=torch.float32)
        else:
            x, y = batch
            sample_weights = torch.ones(len(y), device=device)
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            per_sample_loss = loss_fn(logits, y)
            # Normalize by batch size so pseudo-label weight limits its gradient contribution.
            loss = (per_sample_loss * sample_weights).mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += len(y)
        total_loss += float(loss.item()) * len(y)
        all_true.extend(y.detach().cpu().tolist())
        all_pred.extend(logits.detach().argmax(1).cpu().tolist())
    metric = {
        'loss': total_loss / max(total, 1),
        'accuracy': float(accuracy_score(all_true, all_pred)),
        'macro_f1': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(all_true, all_pred, average='weighted', zero_division=0)),
    }
    if detailed:
        return metric, all_true, all_pred
    return metric


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=('full', 'capped'), required=True)
    p.add_argument('--train', action='store_true', help='Start/resume training; without this only checks data')
    p.add_argument('--allow-unverified', action='store_true', help='Explicitly permit exploratory training with no expert review; report this limitation')
    p.add_argument('--classes-data', default='data/classification')
    p.add_argument('--checkpoint', type=Path, default=BASE)
    p.add_argument('--epochs', type=int, default=5, help='Total fine-tuning epochs (not additional)')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--pseudo-weight', type=float, default=0.25)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--min-reviewed', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = args_parser()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not (0 < args.pseudo_weight <= 1):
        raise ValueError('epochs/batch-size/lr must be positive; 0 < pseudo-weight <= 1')
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ck.get('model_name') != 'EfficientNet-B0' or len(ck.get('classes', [])) != 16:
        raise ValueError('Expected EfficientNet-B0 checkpoint with 16 classes')
    classes = list(ck['classes'])
    if ck.get('image_size', 224) != 224:
        raise ValueError('Expected input 224x224 to match classification_core.py')
    base_hash = sha256_file(args.checkpoint)
    source = SOURCES[args.mode]
    pseudo_rows = read_csv(source)
    if not pseudo_rows:
        raise ValueError('No pseudo-labeled images')
    required = {'image_path', 'predicted_class', 'confidence', 'sha256'}
    if not required.issubset(pseudo_rows[0]):
        raise ValueError(f'Missing pseudo-label columns: {required - set(pseudo_rows[0])}')
    leakage = json.loads(LEAKAGE_REPORT.read_text(encoding='utf-8'))
    if leakage.get('near_check_enabled') is not True or leakage.get('exact_duplicate_images') != 0:
        raise ValueError('Near-duplicate checking must be enabled and exact duplicates resolved first')
    if len(pseudo_rows) != leakage[('confident' if args.mode == 'full' else 'capped')]['exported']:
        raise ValueError('Input candidate count differs from saved leakage check')
    audit = json.loads(AUDIT_REPORT.read_text(encoding='utf-8'))
    if audit.get('inconsistent_review_rows', 0) != 0:
        raise ValueError('Manual review has inconsistent rows')
    review_rows = read_csv(REVIEW)
    review = validate_reviews(classes, review_rows)
    if review['inconsistent']:
        raise ValueError(f'Inconsistent manual review entries: {review["inconsistent"][:5]}')
    manually_rejected = {r['sha256'].lower() for r in review_rows if flag(r.get('is_correct')) is False
                         or (r.get('manual_label') in classes and r.get('manual_label') != r.get('predicted_class'))}
    rejected = 0
    pseudo = []
    unique_hashes = set()
    for r in pseudo_rows:
        h = r['sha256'].strip().lower()
        if h in unique_hashes:
            raise ValueError(f'Duplicate SHA-256 among pseudo candidates: {h}')
        unique_hashes.add(h)
        if h in manually_rejected:
            rejected += 1
            continue
        cls = str(r['predicted_class'])
        if cls not in classes:
            raise ValueError(f'Unexpected class: {cls}')
        confidence = float(r['confidence'])
        if confidence < 0.95:
            raise ValueError(f'Unexpected confidence below 0.95: {confidence}')
        pseudo.append((resolve_image(r), classes.index(cls), args.pseudo_weight))
    data_loaders, actual_classes, class_weights, sizes = build_data(args.classes_data, 16, args.batch_size, args.workers)
    if actual_classes != classes:
        raise ValueError('Classifier checkpoint class order differs from current labeled dataset')
    if sizes != {'train': 8528, 'validation': 1069, 'test': 1065}:
        raise ValueError(f'Split size mismatch; expected original 8528/1069/1065, found {sizes}')
    summary = {
        'mode': args.mode, 'base_epoch': ck['epoch'], 'base_sha256': base_hash,
        'labeled_splits': sizes, 'candidate_input': len(pseudo_rows),
        'manual_rejected_from_candidates': rejected, 'pseudo_kept': len(pseudo),
        'class_counts': dict(Counter(classes[y] for _, y, _ in pseudo)),
        'manual_review': review, 'pseudo_weight': args.pseudo_weight,
        'data_source': str(source), 'source_sha256': sha256_file(source),
        'expert_review_required': not args.allow_unverified,
        'unverified_training': bool(args.allow_unverified),
        'clinical_validation_status': 'NOT_VALIDATED' if args.allow_unverified else 'REVIEW_WORKFLOW',
        'note': 'Pseudo-labels are automatically generated, NOT clinically validated. No patient-level split identifiers available.',
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.allow_unverified:
        print('WARNING: Exploratory experiment with UNVERIFIED medical pseudo-labels; NOT a clinically validated model.', flush=True)
    if not args.train:
        print('\nPREVIEW ONLY. No training. Use --train --allow-unverified for explicitly unverified exploratory training.', flush=True)
        return
    if not args.allow_unverified and review['reviewed'] < args.min_reviewed:
        raise RuntimeError(f'Manual review incomplete: {review["reviewed"]} reviewed, require >= {args.min_reviewed}. '
                           'Have an appropriately qualified reviewer assess the samples; do not invent labels.')
    out = OUTPUTS / args.mode
    ckpt_dir = CKPTS / args.mode
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = ckpt_dir/'best.pth', ckpt_dir/'last.pth'
    manifest = out/'run_config.json'
    fingerprint = {'base_sha256': base_hash, 'source_sha256': summary['source_sha256'],
                   'pseudo_weight': args.pseudo_weight, 'seed': args.seed, 'lr': args.lr,
                   'batch_size': args.batch_size, 'rejected_hashes': sorted(manually_rejected),
                   'labeled_splits': sizes,
                   'allow_unverified': bool(args.allow_unverified),
                   'clinical_validation_status': summary['clinical_validation_status']}
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding='utf-8'))
        if old.get('fingerprint') != fingerprint:
            raise ValueError('Existing experiment has different data/settings. Do not overwrite; archive old run first.')
    else:
        manifest.write_text(json.dumps({'fingerprint': fingerprint, **summary}, ensure_ascii=False, indent=2), encoding='utf-8')
    model = build_model('EfficientNet-B0', 16, pretrained=False).to(device)
    model.load_state_dict(ck['model_state_dict'])
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    start, best_f1, best_epoch = 1, -1.0, 0
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['fingerprint'] != fingerprint:
            raise ValueError('Checkpoint does not match current data/settings')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        start = saved['epoch'] + 1
        best_f1, best_epoch = saved['best_f1'], saved['best_epoch']
        torch.set_rng_state(saved['torch_rng_state'])
        if torch.cuda.is_available() and 'cuda_rng_state_all' in saved:
            torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        print(f'Resuming {args.mode} at fine-tune epoch {start}', flush=True)
    dataset = LabeledPlusPseudo(data_loaders['train'].dataset, pseudo)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=(device.type == 'cuda'))
    hist_path = out/'history.csv'
    for ep in range(start, args.epochs+1):
        train_metrics = epoch_metrics(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = epoch_metrics(model, data_loaders['validation'], criterion, device)
        scheduler.step(val_metrics['macro_f1'])
        if val_metrics['macro_f1'] > best_f1:
            best_f1, best_epoch = val_metrics['macro_f1'], ep
            save_checkpoint({'model_state_dict': model.state_dict(), 'model_name': 'EfficientNet-B0',
                             'classes': classes, 'image_size': 224, 'epoch': ep,
                             'best_val_macro_f1': best_f1, 'base_epoch': ck['epoch'],
                             'mode': args.mode, 'fingerprint': fingerprint,
                             'clinical_validation_status': summary['clinical_validation_status']}, best_path)
        row = {'epoch': ep, 'lr': optimizer.param_groups[0]['lr'],
               **{'train_'+k:v for k,v in train_metrics.items()},
               **{'val_'+k:v for k,v in val_metrics.items()}}
        with hist_path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        saved = {'model_state_dict': model.state_dict(),
                 'optimizer_state_dict': optimizer.state_dict(),
                 'scheduler_state_dict': scheduler.state_dict(),
                 'torch_rng_state': torch.get_rng_state(),
                 'epoch': ep, 'best_f1': best_f1, 'best_epoch': best_epoch,
                 'fingerprint': fingerprint,
                 'clinical_validation_status': summary['clinical_validation_status']}
        if device.type == 'cuda':
            saved['cuda_rng_state_all'] = torch.cuda.get_rng_state_all()
        save_checkpoint(saved, last_path)
        print(f'Epoch {ep:02d}/{args.epochs}: train F1 {train_metrics["macro_f1"]:.4f}; '
              f'validation F1 {val_metrics["macro_f1"]:.4f}; '
              f'validation Acc {val_metrics["accuracy"]:.4f} | saved', flush=True)
    if not best_path.is_file():
        raise FileNotFoundError(f'No best checkpoint: {best_path}')
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(best['model_state_dict'])
    test, targets, preds = epoch_metrics(model, data_loaders['test'], criterion, device, detailed=True)
    labels = list(range(16))
    report = classification_report(targets, preds, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    import pandas as pd
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv', encoding='utf-8-sig')
    pd.DataFrame(confusion_matrix(targets, preds, labels=labels), index=classes,
                 columns=classes).to_csv(out/'confusion_matrix.csv', encoding='utf-8-sig')
    pd.DataFrame({'target': targets, 'prediction': preds}).to_csv(out/'test_predictions.csv', index=False)
    result = {'mode': args.mode, 'best_epoch': best['epoch'],
              'validation_best_macro_f1': best['best_val_macro_f1'],
              'test': test, 'source': summary}
    (out/'test_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Test:', test)
    print('Saved:', out.resolve())


if __name__ == '__main__':
    main()
