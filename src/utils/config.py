from __future__ import annotations
from pathlib import Path
from omegaconf import OmegaConf, DictConfig


def load_config(config_path: str, overrides: list[str] | None = None) -> DictConfig:
    base_path = Path("configs/base.yaml")
    base_cfg = OmegaConf.load(base_path)
    model_cfg = OmegaConf.load(config_path)
    cfg = OmegaConf.merge(base_cfg, model_cfg)
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)
    return cfg
