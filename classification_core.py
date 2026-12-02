"""Shared architecture, transforms, dataset handling from diploma notebook."""
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (efficientnet_b0, EfficientNet_B0_Weights,
    resnet50, ResNet50_Weights, densenet121, DenseNet121_Weights)

MODEL_NAMES = ["EfficientNet-B0", "ResNet-50", "DenseNet-121", "Custom-Residual-CNN"]
SEED=42
IMG_SIZE=224
MEAN=[0.485,0.456,0.406]
STD=[0.229,0.224,0.225]

def set_seed(seed=SEED):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def merge_class(name):
    if name in ("barretts", "barretts-short-segment"):return "barretts"
    if name in ("esophagitis-a", "esophagitis-b-d"):return "esophagitis"
    if name.startswith("ulcerative-colitis-"):return "ulcerative-colitis"
    return name

class ResidualBlock(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(ic,oc,3,stride=stride,padding=1,bias=False),nn.BatchNorm2d(oc),nn.ReLU(inplace=True),nn.Conv2d(oc,oc,3,padding=1,bias=False),nn.BatchNorm2d(oc))
        self.shortcut=nn.Identity() if ic==oc and stride==1 else nn.Sequential(nn.Conv2d(ic,oc,1,stride=stride,bias=False),nn.BatchNorm2d(oc))
        self.relu=nn.ReLU(inplace=True)
    def forward(self,x):return self.relu(self.main(x)+self.shortcut(x))

class CustomResidualCNN(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,32,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.features=nn.Sequential(ResidualBlock(32,32),ResidualBlock(32,64,2),ResidualBlock(64,64),ResidualBlock(64,128,2),ResidualBlock(128,128),ResidualBlock(128,256,2),ResidualBlock(256,256))
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(256,num_classes))
    def forward(self,x):return self.classifier(self.features(self.stem(x)))

def build_model(name,num_classes,pretrained=True):
    if name=="EfficientNet-B0":
        net=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier[1]=nn.Linear(net.classifier[1].in_features,num_classes)
    elif name=="ResNet-50":
        net=resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        net.fc=nn.Linear(net.fc.in_features,num_classes)
    elif name=="DenseNet-121":
        net=densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
        net.classifier=nn.Linear(net.classifier.in_features,num_classes)
    elif name=="Custom-Residual-CNN":net=CustomResidualCNN(num_classes)
    else:raise ValueError(name)
    return net

TRAIN_TRANSFORM=transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE,scale=(.90,1.),ratio=(.9,1.1)),
    transforms.RandomHorizontalFlip(.5),transforms.RandomVerticalFlip(.5),
    transforms.RandomRotation(10),transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.10,hue=.02),
    transforms.ToTensor(),transforms.Normalize(mean=MEAN,std=STD)])
EVAL_TRANSFORM=transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

class ImageDataset(Dataset):
    def __init__(self,records,transform):self.records=records;self.transform=transform
    def __len__(self):return len(self.records)
    def __getitem__(self,i):
        from PIL import Image
        p,y=self.records[i]
        with Image.open(p) as im:image=self.transform(im.convert('RGB'))
        return image,y

def build_data(data_root, n_classes, batch_size, workers):
    """Return datasets; scan recursively for directory classes, as in imagefolder.

    Requires physical train/validation/test partitions from the original notebook.
    """
    root=Path(data_root)
    split_dirs={}
    for split, aliases in {'train':('train',),'validation':('validation','valid'),'test':('test',)}.items():
        opts=[root/a for a in aliases if (root/a).is_dir()]
        if not opts:raise FileNotFoundError(f"Missing {split} folder under {root}. See README.")
        split_dirs[split]=opts[0]
    raw={}
    for split, folder in split_dirs.items():
        files=sorted([p for p in folder.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png')])
        if not files:raise ValueError(f"No images in {folder}")
        raw[split]=[(p,p.parent.name) for p in files]
    original=sorted({name for pairs in raw.values() for _,name in pairs})
    if len(original)!=23:raise ValueError(f"Expected original 23 class folders, found {len(original)}: {original}. Check folder structure.")
    names=original if n_classes==23 else sorted(set(map(merge_class,original)))
    if len(names)!=n_classes:raise ValueError(f"Expected {n_classes} labels; got {len(names)}")
    ids={name:i for i,name in enumerate(names)}
    labeled={split:[(p,ids[name if n_classes==23 else merge_class(name)]) for p,name in pairs] for split,pairs in raw.items()}
    train_y=np.array([y for _,y in labeled['train']]);counts=np.bincount(train_y,minlength=n_classes)
    if (counts==0).any():raise ValueError('Some classes absent from training split')
    weight=1/np.sqrt(counts.astype(np.float32));weight/=weight.mean()
    loaders={split:DataLoader(ImageDataset(records,TRAIN_TRANSFORM if split=='train' else EVAL_TRANSFORM),batch_size=batch_size,shuffle=split=='train',num_workers=workers,pin_memory=torch.cuda.is_available()) for split,records in labeled.items()}
    return loaders,names,torch.tensor(weight,dtype=torch.float32),{s:len(v) for s,v in labeled.items()}
