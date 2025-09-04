from __future__ import annotations
import torch.nn as nn
from torchvision.models import resnet18, resnet50

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        return self.net(x)

class SimCLR(nn.Module):
    def __init__(self, backbone: str = "resnet18", proj_hidden: int = 512, proj_out: int = 128):
        super().__init__()
        if backbone == "resnet18":
            encoder = resnet18(weights=None)
            feat_dim = 512
        elif backbone == "resnet50":
            encoder = resnet50(weights=None)
            feat_dim = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        encoder.fc = nn.Identity()
        self.encoder = encoder
        self.proj = ProjectionHead(feat_dim, proj_hidden, proj_out)
    def forward(self, x):
        h = self.encoder(x)
        from torch.nn import functional as F
        z = self.proj(h)
        return h, F.normalize(z, dim=1)
