import argparse
import csv
import json
import random
import urllib.request
import ssl
import certifi
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF, InterpolationMode
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "segmentation"
RESULTS = ROOT / "results" / "unet"
CHECKPOINTS = ROOT / "checkpoints"
URL = "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-segmented-images.zip"
FIELDS = ["epoch", "train_loss", "train_dice", "train_iou", "val_loss", "val_dice", "val_iou"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_pairs(root):
    matches = []
    for images in root.rglob("images"):
        masks = images.parent / "masks"
        if not masks.is_dir():
            continue
        im = {p.stem.lower(): p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        ma = {p.stem.lower(): p for p in masks.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        names = sorted(im.keys() & ma.keys())
        if names:
            matches.append([(im[n], ma[n]) for n in names])
    return max(matches, key=len) if matches else []


def get_pairs(download):
    DATA.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(DATA)
    if pairs:
        return pairs
    archive = DATA / "hyper-kvasir-segmented-images.zip"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"Dataset is absent in {DATA}. Run with --download, or extract images/ and masks/ there.")
        print(f"Downloading {URL}", flush=True)
        try:
            context = ssl.create_default_context(cafile=certifi.where())

            with urllib.request.urlopen(URL, context=context, timeout=120) as response:
                with open(archive, "wb") as file:
                    shutil.copyfileobj(response, file)
        except Exception:
            archive.unlink(missing_ok=True)
            raise
    print("Extracting dataset...", flush=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            dest = (DATA / member.filename).resolve()
            if not dest.is_relative_to(DATA.resolve()):
                raise ValueError("Unsafe ZIP path")
        z.extractall(DATA)
    pairs = find_pairs(DATA)
    if not pairs:
        raise FileNotFoundError("Can't find matched images/ and masks/ folders after extraction.")
    return pairs


def fixed_splits(pairs, seed):
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = RESULTS / "split_seed42.csv"
    lookup = {im.name: (im, ma) for im, ma in pairs}
    if manifest.exists():
        rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
        if {r["filename"] for r in rows} != set(lookup):
            raise ValueError("Saved split doesn't match dataset. Do not silently generate a new split.")
        splits = {name: [lookup[r["filename"]] for r in rows if r["split"] == name] for name in ("train", "validation", "test")}
        return splits
    tr, other = train_test_split(sorted(pairs, key=lambda p: str(p[0])), test_size=.2, random_state=seed, shuffle=True)
    va, te = train_test_split(other, test_size=.5, random_state=seed, shuffle=True)
    splits = {"train": tr, "validation": va, "test": te}
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "split"])
        w.writeheader()
        for name, items in splits.items():
            for im, _ in items:
                w.writerow({"filename": im.name, "split": name})
    return splits


class PolypDataset(Dataset):
    def __init__(self, pairs, size, augment=False):
        self.pairs, self.size, self.augment = pairs, size, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as ma:
            mask = ma.convert("L")
        image = TF.to_tensor(TF.resize(image, [self.size, self.size], interpolation=InterpolationMode.BILINEAR))
        mask = (TF.to_tensor(TF.resize(mask, [self.size, self.size], interpolation=InterpolationMode.NEAREST)) > .5).float()
        if self.augment:
            if random.random() < .5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < .5:
                image, mask = TF.vflip(image), TF.vflip(mask)
            k = random.randrange(4)
            image, mask = torch.rot90(image, k, (-2, -1)), torch.rot90(mask, k, (-2, -1))
        return image, mask


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.enc1 = DoubleConv(3, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        d = self.enc4(self.pool(c))
        z = self.bottleneck(self.pool(d))
        z = self.dec4(torch.cat((self.up4(z), d), 1))
        z = self.dec3(torch.cat((self.up3(z), c), 1))
        z = self.dec2(torch.cat((self.up2(z), b), 1))
        z = self.dec1(torch.cat((self.up1(z), a), 1))
        return self.out(z)


def loss_function(logits, targets):
    prob = torch.sigmoid(logits)
    inter = (prob * targets).sum((1, 2, 3))
    dice = (2 * inter + 1e-6) / (prob.sum((1, 2, 3)) + targets.sum((1, 2, 3)) + 1e-6)
    return nn.functional.binary_cross_entropy_with_logits(logits, targets) + (1 - dice.mean())


def scores(logits, targets):
    pred = (torch.sigmoid(logits) >= .5).float()
    inter = (pred * targets).sum((1, 2, 3))
    total = pred.sum((1, 2, 3)) + targets.sum((1, 2, 3))
    dice = (2 * inter + 1e-6) / (total + 1e-6)
    iou = (inter + 1e-6) / (total - inter + 1e-6)
    return dice.cpu().tolist(), iou.cpu().tolist()


def epoch_pass(net, loader, device, optimizer=None):
    training = optimizer is not None
    net.train(training)
    losses, ds, js, n_seen = 0., [], [], 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.set_grad_enabled(training):
            logits = net(images)
            loss = loss_function(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        n = images.size(0)
        losses += loss.item() * n
        n_seen += n
        with torch.no_grad():
            dice, iou = scores(logits.detach(), masks)
        ds.extend(dice)
        js.extend(iou)
    return {"loss": losses / n_seen, "dice": float(np.mean(ds)), "iou": float(np.mean(js))}


def save_atomic(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20, help='total epochs, not additional epochs')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--base', type=int, default=32)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--test-only', action='store_true')
    ap.add_argument('--fresh', action='store_true', help='start fresh after manually archiving previous results')
    args = ap.parse_args()
    if args.image_size % 16:
        ap.error('--image-size must be divisible by 16')
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device} | CPU is expected on AMD Radeon integrated graphics')
    pairs = get_pairs(args.download)
    print(f'Found {len(pairs)} image/mask pairs')
    splits = fixed_splits(pairs, args.seed)
    print('Split:', {k: len(v) for k, v in splits.items()})
    loaders = {name: DataLoader(PolypDataset(items, args.image_size, augment=(name == 'train')),
                                batch_size=args.batch_size, shuffle=(name == 'train'), num_workers=0,
                                pin_memory=device.type == 'cuda') for name, items in splits.items()}
    net = UNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=3)
    last = CHECKPOINTS / 'unet_last.pth'
    best = CHECKPOINTS / 'unet_best.pth'
    history_file = RESULTS / 'history.csv'
    config = {'image_size': args.image_size, 'base': args.base, 'seed': args.seed, 'lr': args.lr, 'batch_size': args.batch_size}
    start, best_dice = 1, -1.
    if args.fresh and any(p.exists() for p in (last, best, history_file)):
        raise RuntimeError('Please move/delete existing checkpoints and history before --fresh to avoid accidental loss.')
    if last.exists() and not args.fresh and not args.test_only:
        ckpt = torch.load(last, map_location=device, weights_only=False)
        if ckpt['config'] != config:
            raise ValueError(f'Checkpoint configuration mismatch: {ckpt["config"]} vs {config}. Keep the same settings when resuming.')
        net.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start = ckpt['epoch'] + 1
        best_dice = ckpt['best_val_dice']
        torch.set_rng_state(ckpt['torch_rng'].cpu())
        random.setstate(ckpt['python_rng'])
        np.random.set_state(ckpt['numpy_rng'])
        print(f'Resuming from epoch {start} (best validation Dice {best_dice:.4f})')
    if not args.test_only:
        if start > args.epochs:
            print(f'Already completed {start-1} epochs. Increase --epochs to train more.')
        for epoch in range(start, args.epochs + 1):
            tr = epoch_pass(net, loaders['train'], device, optimizer)
            with torch.no_grad():
                va = epoch_pass(net, loaders['validation'], device)
            scheduler.step(va['dice'])
            if va['dice'] > best_dice:
                best_dice = va['dice']
                save_atomic({'model_state_dict': net.state_dict(), 'epoch': epoch, 'best_val_dice': best_dice,
                             'config': config}, best)
            if not history_file.exists():
                with history_file.open('w', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            with history_file.open('a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writerow({'epoch': epoch, 'train_loss': tr['loss'], 'train_dice': tr['dice'], 'train_iou': tr['iou'],
                            'val_loss': va['loss'], 'val_dice': va['dice'], 'val_iou': va['iou']})
            save_atomic({'model_state_dict': net.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                         'scheduler_state_dict': scheduler.state_dict(), 'epoch': epoch, 'best_val_dice': best_dice,
                         'config': config, 'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
                         'numpy_rng': np.random.get_state()}, last)
            print(f'Epoch {epoch:02d}/{args.epochs}: train Dice {tr["dice"]:.4f}, val Dice {va["dice"]:.4f}, val IoU {va["iou"]:.4f} | saved', flush=True)
    if not best.exists():
        print('No best checkpoint yet: finish at least one epoch first.')
        return
    ckpt = torch.load(best, map_location=device, weights_only=False)
    if ckpt['config']['image_size'] != args.image_size or ckpt['config']['base'] != args.base:
        raise ValueError('Best model requires original --image-size and --base')
    net.load_state_dict(ckpt['model_state_dict'])
    with torch.no_grad():
        te = epoch_pass(net, loaders['test'], device)
    metrics = {'model': 'U-Net', 'best_epoch': ckpt['epoch'], 'best_val_dice': ckpt['best_val_dice'],
               'test': te, 'n_train': len(splits['train']), 'n_validation': len(splits['validation']),
               'n_test': len(splits['test']), 'config': config}
    (RESULTS / 'test_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Test Dice:', f'{te["dice"]:.4f}', 'Test IoU:', f'{te["iou"]:.4f}')
    print('Saved files in:', CHECKPOINTS, RESULTS)


if __name__ == '__main__':
    main()
