"""Approach-2: End-to-End fine-tuning of pre-trained CNNs with class weights and callbacks."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_loader import PreparedDataset, make_dataloaders
from src.utils import build_backbone, get_device, run_with_oom_fallback


class EndToEndClassifier(nn.Module):
    """Pre-trained CNN backbone followed by Dropout and Dense classification head."""

    def __init__(self, model_name: str, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.backbone, feature_dim = build_backbone(model_name, pretrained=True)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> Tuple[float, float]:
    """Run one training or evaluation epoch and return (average_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    # Keep validation in float32 to prevent fp16 overflow in early-epoch BatchNorm/logits.
    use_amp = (device.type == "cuda") and is_train

    running_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            loss = criterion(logits.float(), labels)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_n = labels.size(0)
            running_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_n

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def _predict_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate test predictions using the best restored model checkpoint."""
    model.eval()
    use_amp = device.type == "cuda"
    y_true_list: List[np.ndarray] = []
    y_pred_list: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred_list.append(preds)
        y_true_list.append(labels.numpy())

    return np.concatenate(y_true_list, axis=0), np.concatenate(y_pred_list, axis=0)


def run_end_to_end_training(
    prepared: PreparedDataset,
    model_name: str,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 5,
    num_workers: int = 2,
) -> Dict[str, Any]:
    """Train and evaluate Approach-2 End-to-End CNN on the given dataset."""
    device = get_device()
    num_classes = len(prepared.class_names)

    classes_arr = np.arange(num_classes)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes_arr,
        y=prepared.train_labels,
    )
    class_weights_tensor = torch.tensor(raw_weights, dtype=torch.float32, device=device)

    def _train_with_batch_size(bs: int) -> Dict[str, Any]:
        train_loader, val_loader, test_loader = make_dataloaders(
            prepared,
            batch_size=bs,
            num_workers=num_workers,
            augment_train=True,
        )

        model = EndToEndClassifier(
            model_name=model_name,
            num_classes=num_classes,
            dropout=dropout,
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        history: Dict[str, List[float]] = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
        }

        best_val_loss = float("inf")
        best_epoch = 0
        best_weights = copy.deepcopy(model.state_dict())
        epochs_without_improve = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = _run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
            )
            val_loss, val_acc = _run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                optimizer=None,
                scaler=None,
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_loss)

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            print(
                f"[E2E]  {prepared.key} | {model_name} | Epoch {epoch:02d}/{epochs:02d} | "
                f"loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={current_lr:.2e}"
            )

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                best_weights = copy.deepcopy(model.state_dict())
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= patience:
                    print(
                        f"[E2E]  EarlyStopping triggered at epoch {epoch} "
                        f"(best epoch={best_epoch}, best val_loss={best_val_loss:.4f})."
                    )
                    break

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_sec = time.perf_counter() - t_start

        model.load_state_dict(best_weights)
        y_true, y_pred = _predict_all(model, test_loader, device)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "dataset": prepared.key,
            "dataset_display": prepared.metadata.display_name,
            "model": model_name,
            "approach_key": "end_to_end",
            "approach_label": "Approach-2 (End-to-End)",
            "y_true": y_true,
            "y_pred": y_pred,
            "class_names": prepared.class_names,
            "feature_extraction_time_sec": 0.0,
            "ml_fit_time_sec": 0.0,
            "training_time_sec": train_time_sec,
            "epochs_ran": len(history["epoch"]),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "batch_size_used": bs,
            "class_weights": {
                prepared.class_names[i]: float(raw_weights[i]) for i in range(num_classes)
            },
            "history": history,
        }

    return run_with_oom_fallback(_train_with_batch_size, initial_batch_size=batch_size)
