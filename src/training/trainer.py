"""
Training loop with mixed precision, early stopping, and MLflow logging.
"""
from contextlib import nullcontext
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.training.losses import FocalLoss
from src.utils.checkpoint import save_checkpoint
from src.utils.logger import get_logger

log = get_logger(__name__)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: DictConfig,
        fold: int = 0,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.fold = fold
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)
        # Mixed precision: CUDA supports GradScaler; MPS uses torch.autocast only; CPU disables both
        # GradScaler and autocast are CUDA-only; MPS and CPU run in full precision
        self._use_scaler = self.device.type == "cuda" and cfg.training.mixed_precision
        self._use_autocast = self.device.type == "cuda" and cfg.training.mixed_precision

        if cfg.training.get("use_focal_loss", False):
            self.criterion = FocalLoss(gamma=cfg.training.get("focal_gamma", 2.0))
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
        warmup_epochs = cfg.training.get("warmup_epochs", 0)
        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.training.epochs - warmup_epochs
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.training.epochs
            )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self._use_scaler)
        self.best_val_f1 = 0.0
        self.patience_counter = 0

    def _run_epoch(self, loader: DataLoader, train: bool) -> dict:
        self.model.train(train)
        total_loss, all_preds, all_labels = 0.0, [], []
        mixup_alpha = self.cfg.training.get("mixup_alpha", 0.0)

        with torch.set_grad_enabled(train):
            for batch in loader:
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).float()

                amp_ctx = torch.autocast("cuda") if self._use_autocast else nullcontext()
                with amp_ctx:
                    if train and mixup_alpha > 0 and inputs.size(0) > 1:
                        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                        idx = torch.randperm(inputs.size(0), device=self.device)
                        mixed_inputs = lam * inputs + (1 - lam) * inputs[idx]
                        logits = self.model(mixed_inputs).squeeze(-1)
                        loss = lam * self.criterion(logits, labels) + (1 - lam) * self.criterion(logits, labels[idx])
                    else:
                        logits = self.model(inputs).squeeze(-1)  # (B,) — safe for batch size 1
                        loss = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad()
                    if self._use_scaler:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.training.grad_clip
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.training.grad_clip
                        )
                        self.optimizer.step()

                total_loss += loss.item()
                preds = (torch.sigmoid(logits) > 0.5).long().cpu().tolist()
                all_preds.extend(preds if isinstance(preds, list) else [preds])
                all_labels.extend(labels.long().cpu().tolist())

        f1 = f1_score(all_labels, all_preds, zero_division=0)
        return {"loss": total_loss / len(loader), "f1": f1}

    def fit(self) -> dict:
        model_name = self.cfg.model.name
        patience = self.cfg.training.early_stopping_patience
        best_metrics = {}

        for epoch in range(self.cfg.training.epochs):
            # Two-phase Wav2Vec2 training: unfreeze feature extractor after N epochs
            if (
                model_name == "wav2vec2"
                and epoch == self.cfg.model.get("freeze_feature_extractor_epochs", 3)
            ):
                log.info("Unfreezing Wav2Vec2 feature extractor")
                self.model.unfreeze_feature_extractor()
                # Add newly unfrozen params as a separate param group with lower LR.
                # Cannot rely on existing optimizer groups — feature extractor was
                # excluded at optimizer creation time (requires_grad was False then).
                fe_lr = self.cfg.training.learning_rate * self.cfg.model.get("feature_extractor_lr_scale", 0.1)
                self.optimizer.add_param_group({
                    "params": list(self.model.wav2vec2.feature_extractor.parameters()),
                    "lr": fe_lr,
                })
                log.info(f"Feature extractor added to optimizer with lr={fe_lr:.2e}")

            train_metrics = self._run_epoch(self.train_loader, train=True)
            val_metrics = self._run_epoch(self.val_loader, train=False)
            self.scheduler.step()

            log.info(
                f"Fold {self.fold} | Epoch {epoch+1} | "
                f"train_loss={train_metrics['loss']:.4f} train_f1={train_metrics['f1']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f}"
            )
            mlflow.log_metrics(
                {
                    f"fold{self.fold}/train_loss": train_metrics["loss"],
                    f"fold{self.fold}/train_f1": train_metrics["f1"],
                    f"fold{self.fold}/val_loss": val_metrics["loss"],
                    f"fold{self.fold}/val_f1": val_metrics["f1"],
                },
                step=epoch,
            )

            if val_metrics["f1"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["f1"]
                best_metrics = {**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
                save_checkpoint(
                    self.model, self.optimizer, epoch, self.fold,
                    val_metrics["f1"], self.cfg, model_name
                )
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    log.info(f"Early stopping at epoch {epoch+1}")
                    break

        return best_metrics
