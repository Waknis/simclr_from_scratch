from __future__ import annotations
from torch.utils.data import DataLoader
from torchvision import datasets
from .augmentations import get_simclr_transform, TwoCropTransform

def build_dataloaders(cfg):
    name = cfg["data"]["name"]
    root = cfg["data"]["root"]
    bs = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    download = cfg["data"].get("download", True)

    transform = TwoCropTransform(get_simclr_transform(**cfg["augment"]))
    if name.upper() == "CIFAR10":
        train = datasets.CIFAR10(root, train=True, transform=transform, download=download)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    loader = DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    return loader
