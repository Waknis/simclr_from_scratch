from __future__ import annotations
from typing import Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from .model import SimCLR
from .utils import device_auto, seed_everything

def build_eval_dataloaders(cfg):
    root = cfg["data"]["root"]
    bs = cfg["eval"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])
    train = datasets.CIFAR10(root, train=True, transform=transform_train, download=True)
    test = datasets.CIFAR10(root, train=False, transform=transform_test, download=True)

    return (
        DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True),
        DataLoader(test, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True),
    )

def linear_eval(cfg: Dict[str, Any]):
    seed_everything(cfg["seed"])
    device = device_auto()

    model = SimCLR(
        backbone=cfg["model"]["backbone"],
        proj_hidden=cfg["model"]["proj_hidden"],
        proj_out=cfg["model"]["proj_out"],
    )
    ckpt = cfg.get("eval", {}).get("ckpt") or cfg["trainer"]["ckpt_path"]
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    encoder = model.encoder
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    feat_dim = 512 if cfg["model"]["backbone"] == "resnet18" else 2048
    classifier = nn.Linear(feat_dim, 10).to(device)

    lr = cfg["eval"]["lr"]
    wd = cfg["eval"]["weight_decay"]
    max_epochs = cfg["eval"]["max_epochs"]

    opt = optim.SGD(classifier.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    ce = nn.CrossEntropyLoss()

    train_loader, test_loader = build_eval_dataloaders(cfg)

    encoder.eval()
    classifier.train()
    for epoch in range(max_epochs):
        pbar = tqdm(train_loader, desc=f"linear epoch {epoch+1}/{max_epochs}")
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                h = encoder(x)
            logits = classifier(h)
            loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    encoder.eval()
    classifier.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="eval"):
            x = x.to(device)
            y = y.to(device)
            h = encoder(x)
            logits = classifier(h)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
    acc = correct / total
    print(f"Test accuracy (linear probe): {acc:.4f}")
    return acc
