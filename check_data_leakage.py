from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Cannot find {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def resolve_unlabeled_path(row: dict, root: Path) -> Path:
    # The saved CSV can contain Windows absolute paths. Prefer current
    # project files when these paths are unavailable.
    raw = str(row.get('image_path', '')).strip()
    if raw:
        source = Path(raw)
        if source.is_file():
            return source
        candidate = root / source
        if candidate.is_file():
            return candidate
        candidate = root / 'data' / 'unlabeled_sample' / source.name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Unlabeled image missing: {raw}')


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dhash(path: Path) -> int:
    # Difference hash on 9x8 grayscale pixels. NOT a proof of equivalence.
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        gray = image.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
        pixels = gray.tobytes()
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def labeled_split(path: Path, root: Path) -> str:
    parts = [p.lower() for p in path.relative_to(root).parts]
    for name in ('train', 'validation', 'valid', 'test'):
        if name in parts:
            return 'validation' if name == 'valid' else name
    return 'unknown'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labeled-root', type=Path, default=Path('data/classification'))
    p.add_argument('--predictions', type=Path, default=Path('results/unlabeled/pseudo_labels/all_predictions.csv'))
    p.add_argument('--candidates', type=Path, default=Path('results/unlabeled/pseudo_labels/confident_candidates.csv'))
    p.add_argument('--capped', type=Path, default=Path('results/unlabeled/pseudo_audit/candidates_cap_100.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('results/unlabeled/leakage_check'))
    p.add_argument('--project-root', type=Path, default=Path('.'))
    p.add_argument('--near-threshold', type=int, default=4, help='Flag dHash Hamming distance <= this threshold (0..64)')
    p.add_argument('--skip-near', action='store_true', help='Only compute SHA-256 exact duplicates')
    args = p.parse_args()
    if not 0 <= args.near_threshold <= 64:
        p.error('--near-threshold must be within 0..64')
    root = args.project_root.resolve()
    labeled_root = args.labeled_root.resolve()
    if not labeled_root.is_dir():
        raise FileNotFoundError(f'Labeled folder not found: {labeled_root}. Run download_classification_data.py first.')
    labeled_paths = sorted(f for f in labeled_root.rglob('*') if f.is_file() and f.suffix.lower() in EXTS)
    if not labeled_paths:
        raise RuntimeError(f'No labeled image files in {labeled_root}. Check --labeled-root.')
    splits = Counter(labeled_split(f, labeled_root) for f in labeled_paths)
    if any(k not in splits for k in ('train', 'validation', 'test')):
        raise RuntimeError(f'Missing train/validation/test folders in {labeled_root}. Found: {dict(splits)}. Refusing incomplete leakage check.')
    all_pred = load_csv(args.predictions)
    candidates = load_csv(args.candidates)
    capped = load_csv(args.capped)
    for name, rows in [('all_predictions', all_pred), ('confident_candidates', candidates), ('candidates_cap', capped)]:
        if not rows or 'sha256' not in rows[0]:
            raise RuntimeError(f'{name}: expected nonempty CSV with sha256 field')
    all_sha = {r['sha256'].strip().lower() for r in all_pred}
    if len(all_sha) != len(all_pred):
        raise RuntimeError('Duplicate SHA-256 in all_predictions; inspect the manifest')
    if not {r['sha256'].strip().lower() for r in candidates}.issubset(all_sha):
        raise RuntimeError('Confident candidates not found in all_predictions')
    if not {r['sha256'].strip().lower() for r in capped}.issubset(all_sha):
        raise RuntimeError('Capped candidates not found in all_predictions')

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print(f'Labeled images: {len(labeled_paths)}, splits: {dict(splits)}', flush=True)
    labeled_data = []
    labeled_by_sha = defaultdict(list)
    broken_labeled = []
    for i, path in enumerate(labeled_paths, 1):
        try:
            item = {'path': str(path), 'split': labeled_split(path, labeled_root),
                    'sha256': file_sha256(path), 'dhash': None if args.skip_near else dhash(path)}
            labeled_data.append(item)
            labeled_by_sha[item['sha256']].append(item)
        except (OSError, ValueError) as e:
            broken_labeled.append({'image_path': str(path), 'error': str(e)})
        if i % 2000 == 0:
            print(f'Indexed labeled: {i}/{len(labeled_paths)}', flush=True)
    if broken_labeled:
        save_csv(out / 'unreadable_labeled.csv', broken_labeled, ['image_path','error'])
        raise RuntimeError(f'{len(broken_labeled)} labeled files unreadable; see {out / "unreadable_labeled.csv"}. Audit aborted.')

    labeled_hashes = [entry['dhash'] for entry in labeled_data] if not args.skip_near else []
    all_labeled_hashes = set(labeled_by_sha)
    exact_matches = []
    near_matches = []
    missing_images = []
    statuses = {}
    print(f'Checking {len(all_pred)} unlabeled images ...', flush=True)
    for i, row in enumerate(all_pred, 1):
        sha = row['sha256'].strip().lower()
        try:
            path = resolve_unlabeled_path(row, root)
            actual_sha = file_sha256(path)
            if actual_sha != sha:
                raise ValueError(f'File SHA differs from manifest ({actual_sha} != {sha})')
            status = 'clear'
            if sha in all_labeled_hashes:
                status = 'exact_duplicate'
                for found in labeled_by_sha[sha]:
                    exact_matches.append({'unlabeled_path': str(path), 'sha256': sha,
                                          'predicted_class':row.get('predicted_class',''),
                                          'labeled_path': found['path'], 'labeled_split': found['split']})
            elif not args.skip_near:
                h = dhash(path)
                # Return the closest labeled match. dHash on visually similar
                # scenes can have false positives/negatives: review required.
                min_dist, min_idx = 65, -1
                for j, labeled_hash in enumerate(labeled_hashes):
                    distance = (h ^ labeled_hash).bit_count()
                    if distance < min_dist:
                        min_dist, min_idx = distance, j
                        if min_dist == 0:
                            break
                if min_dist <= args.near_threshold:
                    status = 'possible_near_duplicate'
                    found = labeled_data[min_idx]
                    near_matches.append({'unlabeled_path': str(path), 'sha256': sha,
                                         'predicted_class': row.get('predicted_class',''),
                                         'labeled_path': found['path'], 'labeled_split':found['split'],
                                         'hamming_distance':min_dist})
            statuses[sha] = status
        except (OSError, ValueError, FileNotFoundError) as e:
            statuses[sha] = 'unreadable_or_hash_mismatch'
            missing_images.append({'image_path':row.get('image_path',''), 'sha256':sha, 'error':str(e)})
        if i % 500 == 0:
            print(f'Checked {i}/{len(all_pred)}', flush=True)

    if missing_images:
        save_csv(out / 'image_errors.csv', missing_images, ['image_path','sha256','error'])
        print(f'WARNING: {len(missing_images)} image errors; affected files excluded.',flush=True)
    save_csv(out / 'exact_duplicates.csv', exact_matches,
             ['unlabeled_path','sha256','predicted_class','labeled_path','labeled_split'])
    save_csv(out / 'possible_near_duplicates.csv', near_matches,
             ['unlabeled_path','sha256','predicted_class','labeled_path','labeled_split','hamming_distance'])

    def export(input_rows: list[dict], name: str) -> dict:
        safe = [r for r in input_rows if statuses.get(r['sha256'].strip().lower()) == 'clear']
        removed = Counter(statuses.get(r['sha256'].strip().lower(), 'unknown') for r in input_rows if statuses.get(r['sha256'].strip().lower()) != 'clear')
        # In --skip-near mode, "clear" means only exact duplicates excluded.
        cols = list(input_rows[0].keys())
        save_csv(out / name, safe, cols)
        return {'input':len(input_rows), 'exported':len(safe), 'excluded_by_reason':dict(removed)}

    report = {
        'labeled_total':len(labeled_data), 'labeled_splits':dict(splits),
        'unlabeled_checked':len(all_pred), 'exact_duplicate_images':sum(s=='exact_duplicate' for s in statuses.values()),
        'possible_near_duplicate_images':sum(s=='possible_near_duplicate' for s in statuses.values()),
        'image_errors':len(missing_images),
        'near_check_enabled':not args.skip_near, 'near_threshold':None if args.skip_near else args.near_threshold,
        'confident':export(candidates, 'confident_no_overlap.csv'),
        'capped':export(capped, 'capped_no_overlap.csv'),
        'elapsed_seconds':round(time.monotonic()-start,1),
        'warnings':[
            'Cleaned exports are NOT validated labels and must be reviewed before retraining.',
            'dHash is a heuristic: near duplicates require visual review; false positives and negatives are possible.',
            'Cannot detect patient-level overlap because patient identifiers are unavailable.',
            'Do not alter train/validation/test partitions based on test-set performance.',
        ],
    }
    (out / 'leakage_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nRESULT:', json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print(f'Files saved to: {out.resolve()}',flush=True)


if __name__ == '__main__':
    main()
