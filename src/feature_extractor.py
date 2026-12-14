"""Approach-1: Pre-trained CNN feature extraction + traditional ML (SVM & Logistic Regression)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch.utils.data import DataLoader

from src.data_loader import PreparedDataset, make_dataloaders
from src.utils import build_backbone, get_device, run_with_oom_fallback


@torch.no_grad()
def _extract_split_features(
    backbone: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen CNN backbone over a DataLoader to obtain GAP feature vectors."""
    feats_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            feats = backbone(images)
        feats_list.append(feats.float().cpu().numpy())
        labels_list.append(labels.numpy())

    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def extract_features_for_dataset(
    prepared: PreparedDataset,
    model_name: str,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Dict[str, Any]:
    """Extract Global Average Pooled features for Train and Test splits."""
    device = get_device()
    backbone, feat_dim = build_backbone(model_name, pretrained=True)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone = backbone.to(device)

    def _run_extraction(bs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        train_loader, _, test_loader = make_dataloaders(
            prepared,
            batch_size=bs,
            num_workers=num_workers,
            augment_train=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        x_train, y_train = _extract_split_features(backbone, train_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_extract_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        x_test, y_test = _extract_split_features(backbone, test_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        test_extract_sec = time.perf_counter() - t1

        return x_train, y_train, x_test, y_test, train_extract_sec, test_extract_sec

    x_train, y_train, x_test, y_test, train_ext_sec, test_ext_sec = run_with_oom_fallback(
        _run_extraction, initial_batch_size=batch_size
    )

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[FEAT] {prepared.key} | {model_name}: extracted {x_train.shape[0]} train & "
        f"{x_test.shape[0]} test vectors (dim={feat_dim}) in {train_ext_sec:.2f}s (train) + {test_ext_sec:.2f}s (test)."
    )
    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test,
        "feature_dim": feat_dim,
        "feature_extraction_time_sec": train_ext_sec,
        "test_extraction_time_sec": test_ext_sec,
    }


def run_feature_learning_classifiers(
    prepared: PreparedDataset,
    model_name: str,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run Approach-1: frozen CNN feature extraction followed by SVM and Logistic Regression."""
    bundle = extract_features_for_dataset(
        prepared=prepared,
        model_name=model_name,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    x_train = bundle["X_train"]
    y_train = bundle["y_train"]
    x_test = bundle["X_test"]
    y_test = bundle["y_test"]
    feat_time = bundle["feature_extraction_time_sec"]

    classifiers = {
        "svm": (
            "Approach-1 (SVM)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="linear", class_weight="balanced", random_state=seed)),
                ]
            ),
        ),
        "lr": (
            "Approach-1 (LR)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
                ]
            ),
        ),
    }

    results: List[Dict[str, Any]] = []
    for approach_key, (approach_label, pipeline) in classifiers.items():
        t_start = time.perf_counter()
        pipeline.fit(x_train, y_train)
        ml_fit_time = time.perf_counter() - t_start

        y_pred = pipeline.predict(x_test)
        total_train_time = feat_time + ml_fit_time

        print(
            f"[ML]   {prepared.key} | {model_name} | {approach_label}: "
            f"feat={feat_time:.2f}s + fit={ml_fit_time:.2f}s = {total_train_time:.2f}s"
        )
        results.append(
            {
                "dataset": prepared.key,
                "dataset_display": prepared.metadata.display_name,
                "model": model_name,
                "approach_key": approach_key,
                "approach_label": approach_label,
                "y_true": y_test,
                "y_pred": y_pred,
                "class_names": prepared.class_names,
                "feature_extraction_time_sec": feat_time,
                "ml_fit_time_sec": ml_fit_time,
                "training_time_sec": total_train_time,
                "feature_dim": bundle["feature_dim"],
            }
        )
    return results
