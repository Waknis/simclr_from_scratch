from __future__ import annotations
import os, random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

def device_auto():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def seed_everything(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(False)

class CSVLogger:
    def __init__(self, path: str, header: str = "epoch,step,loss"):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w") as f:
                f.write(header + "\n")
    def log(self, epoch: int, step: int, loss: float):
        with open(self.path, "a") as f:
            f.write(f"{epoch},{step},{loss:.6f}\n")

def save_ckpt(model: torch.nn.Module, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def cosine_scheduler(optimizer, max_epochs: int, warmup_epochs: int):
    import numpy as np
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def maybe_writer(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    try:
        return SummaryWriter(log_dir=log_dir)
    except Exception:
        return None
