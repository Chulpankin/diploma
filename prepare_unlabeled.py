"""Prepare a deterministic sample of Hyper-Kvasir unlabeled images.

Requires: Pillow. Works with either the official ZIP archive or an extracted
folder. Does NOT download the full archive or train any model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--zip', dest='archive', type=Path, help='Downloaded Hyper-Kvasir unlabeled ZIP')
    source.add_argument('--folder', type=Path, help='Directory containing extracted unlabeled images')
    p.add_argument('--count', type=int, default=3000, help='Number of valid images to select')
    p.add_argument('--seed', type=int, default=42, help='Sampling seed')
    p.add_argument('--output-dir', type=Path, default=Path('data/unlabeled_sample'))
    p.add_argument('--manifest', type=Path, default=Path('results/unlabeled/sample_manifest.csv'))
    p.add_argument('--max-pixels', type=int, default=50_000_000, help='Pillow decompression bomb threshold')
    return p.parse_args()


def prepare_candidates(args):
    if args.archive:
        if not args.archive.is_file():
            raise FileNotFoundError(f'Archive not found: {args.archive}')
        zf = zipfile.ZipFile(args.archive, 'r')
        entries = [item for item in zf.infolist() if not item.is_dir()
                   and Path(item.filename).suffix.lower() in IMAGE_EXTS]
        def read(item):
            with zf.open(item, 'r') as f:
                return f.read()
        def name(item):
            return item.filename
        return entries, read, name, zf

    if not args.folder.is_dir():
        raise FileNotFoundError(f'Folder not found: {args.folder}')
    entries = [p for p in args.folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    def read(item):
        return item.read_bytes()
    def name(item):
        return str(item.relative_to(args.folder)).replace('\\', '/')
    return entries, read, name, None


def main():
    args = parse_args()
    if args.count <= 0:
        raise ValueError('--count must be positive')
    Image.MAX_IMAGE_PIXELS = args.max_pixels
    candidates, read, original_name, archive_handle = prepare_candidates(args)
    if not candidates:
        raise RuntimeError('No images found. Check the archive or folder you provided.')
    print(f'Found {len(candidates)} candidate images.')
    if args.count > len(candidates):
        raise ValueError(f'Requested {args.count}, but source contains only {len(candidates)} images')

    # Determinism independent of filesystem traversal / ZIP member order.
    candidates.sort(key=original_name)
    random.Random(args.seed).shuffle(candidates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_sha = set()
    skipped = 0
    try:
        for item in candidates:
            if len(rows) >= args.count:
                break
            src = original_name(item)
            try:
                content = read(item)
                # verify decodes instead of merely trusting file extension
                with Image.open(io.BytesIO(content)) as im:
                    im.verify()
                with Image.open(io.BytesIO(content)) as im:
                    im.load()
                    width, height = im.size
                digest = hashlib.sha256(content).hexdigest()
                if digest in seen_sha:
                    skipped += 1
                    continue
                # The digest guarantees unique names even when ZIP has repeated basenames.
                extension = Path(src).suffix.lower()
                dest = args.output_dir / f'{digest[:20]}{extension}'
                if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f'Existing output filename collision: {dest}')
                if not dest.exists():
                    dest.write_bytes(content)
                seen_sha.add(digest)
                rows.append({
                    'image_path': dest.resolve().as_posix(),
                    'source_name': src,
                    'sha256': digest,
                    'width': width,
                    'height': height,
                    'label': '',
                    'status': 'unlabeled',
                })
                if len(rows) % 500 == 0:
                    print(f'Validated {len(rows)}/{args.count} images (skipped: {skipped})')
            except (OSError, ValueError, UnidentifiedImageError, zipfile.BadZipFile) as exc:
                skipped += 1
                print(f'Skipping unreadable image {src}: {exc}', file=sys.stderr)
    finally:
        if archive_handle is not None:
            archive_handle.close()

    columns = ['image_path', 'source_name', 'sha256', 'width', 'height', 'label', 'status']
    with args.manifest.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        'source': str(args.archive or args.folder),
        'requested': args.count,
        'selected': len(rows),
        'candidates': len(candidates),
        'skipped': skipped,
        'seed': args.seed,
        'manifest': str(args.manifest),
        'output_dir': str(args.output_dir),
    }
    summary_path = args.manifest.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if len(rows) < args.count:
        print('Warning: fewer valid unique images than requested.', file=sys.stderr)


if __name__ == '__main__':
    main()
