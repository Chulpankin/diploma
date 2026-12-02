"""Download the SAME train/valid/test archives used by the original Colab notebook.
Run from the project root: python download_classification_data.py
"""
import argparse
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = 'sahilur/hyper-kvasir-labeled-images'
FILES = {'train': 'train.zip', 'validation': 'valid.zip', 'test': 'test.zip'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/classification')
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()
    root = Path(args.output)
    for split, name in FILES.items():
        folder = root / split
        if args.skip_existing and folder.exists() and any(folder.rglob('*.jpg')):
            print(f'{split}: already exists, skipping', flush=True)
            continue
        print(f'Downloading {name}...', flush=True)
        archive_path = hf_hub_download(repo_id=REPO_ID, repo_type='dataset', filename=name)
        print(f'Extracting to {folder}...', flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                target = (folder / item.filename).resolve()
                if not target.is_relative_to(folder.resolve()):
                    raise RuntimeError(f'Unsafe ZIP path: {item.filename}')
            archive.extractall(folder)
        count = sum(1 for p in folder.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        print(f'{split}: {count} images', flush=True)
    print('Finished. The archives are cached by Hugging Face; extracted files remain in your project.')

if __name__ == '__main__':
    main()
