from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_SOURCE = Path('results/unlabeled/pseudo_labels')
DEFAULT_OUTPUT = Path('results/unlabeled/pseudo_audit')


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'File not found: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def resolve_image(raw_path, project_root):
    path = Path(raw_path)
    if path.is_file():
        return path
    # Original paths may point to another machine or a renamed project.
    match = project_root / 'data' / 'unlabeled_sample' / path.name
    if match.is_file():
        return match
    return None


def load_font(size=17):
    candidates = [
        'C:/Windows/Fonts/arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
    ]
    for f in candidates:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_sheets(rows, folder, root, columns=5, per_sheet=25, thumb=210):
    folder.mkdir(parents=True, exist_ok=True)
    font = load_font(17)
    small = load_font(14)
    produced = []
    missing = []
    tile_h = thumb + 74
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start:start + per_sheet]
        nrows = math.ceil(len(chunk) / columns)
        sheet = Image.new('RGB', (columns * thumb, nrows * tile_h), '#f4f5f7')
        draw = ImageDraw.Draw(sheet)
        for idx, r in enumerate(chunk, start=start):
            x = ((idx - start) % columns) * thumb
            y = ((idx - start) // columns) * tile_h
            path = resolve_image(r.get('image_path', ''), root)
            if path:
                try:
                    with Image.open(path) as im:
                        img = ImageOps.contain(im.convert('RGB'), (thumb - 12, thumb - 12))
                    sheet.paste(img, (x + (thumb - img.width)//2, y + (thumb-img.height)//2))
                except (OSError, ValueError):
                    missing.append(r.get('image_path', ''))
                    draw.text((x + 10, y + 60), 'Image unreadable', font=font, fill='#a31515')
            else:
                missing.append(r.get('image_path', ''))
                draw.text((x + 10, y + 60), 'Image missing', font=font, fill='#a31515')
            label = str(r.get('predicted_class', 'unknown'))
            conf = str(r.get('confidence', '?'))
            draw.text((x + 8, y + thumb), f'#{idx+1}  {label[:23]}', font=small, fill='#1b1b1b')
            draw.text((x + 8, y + thumb + 22), f'confidence {conf[:7]}', font=small, fill='#1b1b1b')
            draw.text((x + 8, y + thumb + 44), Path(r.get('image_path', '')).stem[:18], font=small, fill='#505050')
        name = folder / f'review_{start // per_sheet + 1:02d}.jpg'
        sheet.save(name, quality=88)
        produced.append(str(name))
    return produced, missing


def truthy(value):
    x = str(value or '').strip().lower()
    if x in {'1','true','yes','y','да','верно','correct'}:
        return True
    if x in {'0','false','no','n','нет','неверно','incorrect'}:
        return False
    return None


def review_stats(rows, names):
    per_class = defaultdict(lambda: {'reviewed':0, 'correct':0, 'incorrect':0, 'ambiguous':0})
    reviewed = 0
    correct = 0
    mismatches = []
    inconsistent = []
    for r in rows:
        pred = r.get('predicted_class','')
        manual_label = str(r.get('manual_label','') or '').strip()
        manual_flag = truthy(r.get('is_correct'))
        if manual_flag is None and manual_label in names:
            manual_flag = (pred == manual_label)
        if manual_flag is not None and manual_label in names and manual_flag != (pred == manual_label):
            inconsistent.append(r.get('image_path',''))
            continue
        if manual_flag is None:
            if manual_label or str(r.get('review_notes','')).strip():
                per_class[pred]['ambiguous'] += 1
            continue
        reviewed += 1
        correct += int(manual_flag)
        per_class[pred]['reviewed'] += 1
        per_class[pred]['correct' if manual_flag else 'incorrect'] += 1
        if not manual_flag:
            mismatches.append(r)
    return {
        'reviewed': reviewed, 'correct':correct, 'incorrect':reviewed-correct,
        'accuracy_on_reviewed_sample':round(correct/reviewed,4) if reviewed else None,
        'per_class': dict(per_class), 'inconsistent_rows': inconsistent,
        'incorrect_rows': mismatches,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--project-root', type=Path, default=Path('.'))
    p.add_argument('--cap', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sheet-columns', type=int, default=5)
    p.add_argument('--sheet-size', type=int, default=25)
    p.add_argument('--labeled-hashes', type=Path, default=None,
                   help='Optional CSV containing sha256 of labeled images for exact duplicate checks')
    args=p.parse_args()
    if args.cap < 1 or args.sheet_columns < 1 or args.sheet_size < 1:
        p.error('cap, sheet-columns and sheet-size must be positive')
    src=args.source_dir
    out=args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    all_pred=read_csv(src/'all_predictions.csv')
    candidates=read_csv(src/'confident_candidates.csv')
    source_review=read_csv(src/'manual_review_sample.csv')
    meta=json.loads((src/'summary.json').read_text(encoding='utf-8'))
    names=meta['class_names_in_checkpoint_order']
    if len({r['sha256'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate SHA-256 among confident candidates')
    cand_hashes={r['sha256'] for r in candidates}
    if not cand_hashes.issubset({r['sha256'] for r in all_pred}):
        raise ValueError('Candidates do not match all_predictions.csv')

    # Manual review is performed by editing a COPY. Preserve any previous edits.
    review_path=out/'manual_review_working.csv'
    if not review_path.exists():
        columns=list(source_review[0].keys()) if source_review else ['image_path','sha256','predicted_class','confidence','manual_label','is_correct','review_notes']
        write_csv(review_path, source_review, columns)
        print(f'Created editable manual review CSV: {review_path}')
    else:
        print(f'Using existing manual review CSV (not overwritten): {review_path}')
    review=read_csv(review_path)
    invalid=[r.get('sha256') for r in review if r.get('sha256') not in cand_hashes]
    if invalid:
        raise ValueError(f'Manual review contains images not in candidates: {invalid[:3]}')

    counts_before=Counter(r['predicted_class'] for r in all_pred)
    counts_confident=Counter(r['predicted_class'] for r in candidates)
    balanced=[]
    for cls in names:
        group=[r for r in candidates if r['predicted_class']==cls]
        # Deterministic highest-confidence cap. This is NOT a balanced sample
        # when few or zero high-confidence images exist for a class.
        group.sort(key=lambda r:(-float(r['confidence']),r['sha256']))
        balanced.extend(group[:args.cap])
    count_balanced=Counter(r['predicted_class'] for r in balanced)
    cols=list(candidates[0].keys()) if candidates else list(all_pred[0].keys())
    write_csv(out/f'candidates_cap_{args.cap}.csv', balanced, cols)
    write_csv(out/'distribution_comparison.csv', [
        {'class_name': c, 'all_predictions':counts_before[c],
         'confident_candidates':counts_confident[c], 'capped_candidates':count_balanced[c]}
        for c in names], ['class_name','all_predictions','confident_candidates','capped_candidates'])
    # For a side-by-side human visual audit of the pre-existing stratified sample.
    sheets, missing=make_sheets(review,out/'contact_sheets',args.project_root.resolve(),args.sheet_columns,args.sheet_size)
    stats=review_stats(review, set(names))
    audit_rows=[
        {'class_name':c, **stats['per_class'].get(c, {'reviewed':0,'correct':0,'incorrect':0,'ambiguous':0})}
        for c in names]
    write_csv(out/'manual_review_report.csv',audit_rows,['class_name','reviewed','correct','incorrect','ambiguous'])

    duplicate_info={'status':'not_checked','matches':None}
    if args.labeled_hashes:
        labeled=read_csv(args.labeled_hashes)
        if labeled and 'sha256' not in labeled[0]:
            raise ValueError('--labeled-hashes CSV must contain sha256 column')
        lhashes={r['sha256'].lower().strip() for r in labeled if r.get('sha256')}
        overlaps=[r for r in candidates if r['sha256'].lower().strip() in lhashes]
        write_csv(out/'exact_duplicate_matches.csv',overlaps,cols)
        duplicate_info={'status':'exact_sha256_checked','matches':len(overlaps)}

    summary={
        'all_predictions':len(all_pred), 'confident_candidates':len(candidates),
        'threshold':meta.get('threshold'), 'cap_per_class':args.cap,
        'capped_candidates':len(balanced),
        'class_distribution_capped':dict(count_balanced),
        'manual_review_rows':len(review),
        'reviewed':stats['reviewed'], 'correct':stats['correct'],
        'manual_accuracy_on_reviewed':stats['accuracy_on_reviewed_sample'],
        'inconsistent_review_rows':len(stats['inconsistent_rows']),
        'missing_review_images':len(missing),
        'contact_sheets':sheets,
        'exact_duplicate_check':duplicate_info,
        'warnings':[
            'Capped candidate CSV is preliminary; it is NOT verified training data.',
            'A confidence threshold is not the same as correctness.',
            'If labeled hashes were not supplied, exact leakage checks are not done.',
            'Even with SHA-256 checks, near-duplicates and patient overlap remain unverified.',
            'Manual review requires suitable endoscopy expertise; mark uncertain cases explicitly.',
        ],
    }
    (out/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Processed: {len(all_pred)} predictions; confident: {len(candidates)}; capped: {len(balanced)}')
    print(f"Manual review: {stats['reviewed']}/{len(review)} confirmed; accuracy: {stats['accuracy_on_reviewed_sample']}")
    print(f'Contact sheets: {len(sheets)}; missing/unreadable images: {len(missing)}')
    print(f'Files in: {out.resolve()}')
    if missing:
        print('Check image paths. Missing examples are listed in the contact sheets.')


if __name__=='__main__':
    main()
