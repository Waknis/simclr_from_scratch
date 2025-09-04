from __future__ import annotations
import torch
import torch.nn as nn

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    assert z1.shape == z2.shape
    b, _ = z1.shape
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -9e15)
    targets = torch.arange(b, device=z.device)
    labels = torch.cat([targets + b, targets], dim=0)
    return nn.CrossEntropyLoss()(sim, labels)
