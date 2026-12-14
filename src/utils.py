"""Shared utilities for device management, reproducibility, backbone loading, and OOM handling."""

from __future__ import annotations

import gc
import random
from typing import Callable, Tuple, TypeVar

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

T = TypeVar("T")

SUPPORTED_MODELS = ("resnet50", "densenet121", "efficientnet_b0")


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    """Return CUDA device if available and usable, otherwise CPU."""
    if torch.cuda.is_available():
        try:
            # Verify kernels exist for the attached GPU architecture (e.g., sm_120).
            _ = torch.zeros(1, device="cuda") + 1
            return torch.device("cuda")
        except RuntimeError as exc:
            print(f"[WARN] CUDA detected but unusable ({exc}); falling back to CPU.")
    return torch.device("cpu")


def build_backbone(model_name: str, pretrained: bool = True) -> Tuple[nn.Module, int]:
    """Load an ImageNet pre-trained CNN backbone with its classification head removed.

    All supported torchvision architectures apply AdaptiveAvgPool2d((1, 1))
    before their final linear classifier, so replacing the classifier layer with
    nn.Identity() exposes the Global Average Pooled feature vector directly.

    Args:
        model_name: One of 'resnet50', 'densenet121', 'efficientnet_b0'.
        pretrained: Whether to load ImageNet pre-trained weights.

    Returns:
        Tuple of (backbone_module, output_feature_dim).
    """
    name = model_name.lower().strip()
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return backbone, feature_dim

    if name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)
        feature_dim = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        return backbone, feature_dim

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        feature_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        return backbone, feature_dim

    raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")


def run_with_oom_fallback(fn: Callable[[int], T], initial_batch_size: int, min_batch_size: int = 4) -> T:
    """Execute a batch-size-parameterized callable, halving batch_size on CUDA OOM."""
    batch_size = max(int(initial_batch_size), min_batch_size)
    while True:
        try:
            return fn(batch_size)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            next_bs = batch_size // 2
            if next_bs < min_batch_size:
                raise RuntimeError(
                    f"CUDA out of memory even at minimum batch size ({batch_size})."
                )
            print(f"[WARN] CUDA OOM at batch_size={batch_size}; retrying with batch_size={next_bs}.")
            batch_size = next_bs
