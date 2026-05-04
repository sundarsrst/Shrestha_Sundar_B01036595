from __future__ import annotations
from pathlib import Path
import torch
from omegaconf import DictConfig, OmegaConf


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    fold: int,
    val_f1: float,
    cfg: DictConfig,
    name: str,
) -> Path:
    checkpoint_dir = Path(cfg.paths.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"{name}_fold{fold}_best.pt"
    torch.save(
        {
            "epoch": epoch,
            "fold": fold,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_f1": val_f1,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )
    return path


def load_checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt
