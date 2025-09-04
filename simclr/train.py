from __future__ import annotations
from typing import Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from .data import build_dataloaders
from .model import SimCLR
from .losses import nt_xent_loss
from .utils import device_auto, seed_everything, save_ckpt, CSVLogger, cosine_scheduler, maybe_writer

def pretrain(cfg: Dict[str, Any]):
    seed_everything(cfg["seed"])
    device = device_auto()

    loader = build_dataloaders(cfg)

    model = SimCLR(
        backbone=cfg["model"]["backbone"],
        proj_hidden=cfg["model"]["proj_hidden"],
        proj_out=cfg["model"]["proj_out"],
    ).to(device)

    optimizer = optim.SGD(model.parameters(), lr=cfg["optim"]["lr"], momentum=cfg["optim"]["momentum"], weight_decay=cfg["optim"]["weight_decay"])
    scheduler = cosine_scheduler(optimizer, cfg["trainer"]["max_epochs"], cfg["optim"]["warmup_epochs"])

    amp_enabled = cfg["trainer"].get("amp", False) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    csvlog = CSVLogger(cfg["trainer"]["csv_log"])
    writer = maybe_writer(cfg["trainer"]["log_dir"])

    max_epochs = cfg["trainer"]["max_epochs"]
    temperature = cfg["trainer"]["temperature"]
    clip_norm = cfg["trainer"]["clip_grad_norm"]
    log_every = cfg["trainer"]["log_every"]
    ckpt_path = cfg["trainer"]["ckpt_path"]

    model.train()
    global_step = 0
    for epoch in range(max_epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{max_epochs}")
        for step, ((x1, x2), _) in enumerate(pbar):
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type if device.type != "cpu" else "cpu", enabled=amp_enabled):
                _, z1 = model(x1)
                _, z2 = model(x2)
                loss = nt_xent_loss(z1, z2, temperature=temperature)

            if amp_enabled:
                scaler.scale(loss).backward()
                if clip_norm and clip_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_norm and clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()

            csvlog.log(epoch, global_step, float(loss.item()))
            if writer:
                writer.add_scalar("train/loss", float(loss.item()), global_step)

            if (global_step % log_every) == 0:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            global_step += 1

        scheduler.step()
        save_ckpt(model, ckpt_path)

    return ckpt_path
