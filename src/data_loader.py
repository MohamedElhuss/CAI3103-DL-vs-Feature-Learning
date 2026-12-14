"""Dataset downloading, medical-safe preprocessing, augmentation, and stratified splitting."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_CONFIGS: Dict[str, Dict[str, str]] = {
    "chest_xray": {
        "display_name": "Chest X-Ray Images (Pneumonia)",
        "kaggle_slug": "paultimothymooney/chest-xray-pneumonia",
        "local_dir": "data/chest_xray",
        "domain": "Medical Diagnosis",
        "source": "Kaggle (Paul Mooney) / Mendeley Data (Kermany et al.)",
    },
    "brain_mri": {
        "display_name": "Brain MRI Images (Tumor Detection)",
        "kaggle_slug": "masoudnickparvar/brain-tumor-mri-dataset",
        "local_dir": "data/brain_mri",
        "domain": "Medical Imaging",
        "source": "Kaggle (Masoud Nickparvar Brain Tumor MRI Dataset)",
    },
}

TRAIN_DIR_ALIASES = {"train", "training"}
VAL_DIR_ALIASES = {"val", "valid", "validation"}
TEST_DIR_ALIASES = {"test", "testing"}
IGNORED_DIRS = {"__macosx"}


@dataclass
class DatasetMetadata:
    """Structured metadata for a prepared medical imaging dataset."""

    dataset_key: str
    display_name: str
    source: str
    domain: str
    root_path: str
    target_resolution: str
    target_channels: int
    raw_color_modes: Dict[str, int]
    raw_resolution_summary: str
    num_classes: int
    class_names: List[str]
    total_samples: int
    class_counts_total: Dict[str, int]
    split_strategy: str
    split_counts: Dict[str, Dict[str, int]]


@dataclass
class PreparedDataset:
    """Container holding PyTorch datasets, class labels, and logged metadata."""

    key: str
    class_names: List[str]
    train_dataset: "MedicalImageDataset"
    val_dataset: "MedicalImageDataset"
    test_dataset: "MedicalImageDataset"
    train_labels: np.ndarray
    val_labels: np.ndarray
    test_labels: np.ndarray
    metadata: DatasetMetadata


class MedicalImageDataset(Dataset):
    """PyTorch Dataset that converts medical scans to 3-channel RGB tensors."""

    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            # Medical X-Ray / MRI scans are often grayscale ('L'); convert to 3-ch RGB
            # so they match ImageNet-pretrained CNN input channels (224 x 224 x 3).
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            tensor = transforms.ToTensor()(rgb_img)
        return tensor, int(label)


def get_transforms(augment: bool = False) -> transforms.Compose:
    """Build deterministic evaluation or medical-safe training transforms."""
    ops: List[object] = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if augment:
        # Clinically valid augmentations: preserve anatomical top-bottom orientation
        # (no vertical flips or extreme warping).
        ops.extend(
            [
                transforms.RandomRotation(degrees=12),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.08, 0.08),
                    scale=(0.90, 1.10),
                ),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def get_visual_augmentation_transform() -> transforms.Compose:
    """Return medical-safe augmentation transform without ImageNet normalization for plotting."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(degrees=12),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
            ),
        ]
    )


def _is_valid_dir(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith(".") and path.name.lower() not in IGNORED_DIRS


def _has_images(directory: Path) -> bool:
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def _resolve_dataset_root(base_dir: Path) -> Path:
    """Descend wrapper folders (e.g. chest_xray/chest_xray) until splits or classes appear."""
    current = base_dir
    for _ in range(4):
        subdirs = [d for d in current.iterdir() if _is_valid_dir(d)]
        if not subdirs:
            break
        subdir_names = {d.name.lower() for d in subdirs}
        # Stop if split folders or class folders containing images are found.
        if subdir_names & (TRAIN_DIR_ALIASES | TEST_DIR_ALIASES | VAL_DIR_ALIASES):
            return current
        if any(_has_images(d) for d in subdirs):
            return current
        if len(subdirs) == 1:
            current = subdirs[0]
        else:
            break
    return current


def _download_or_locate_dataset(dataset_key: str, data_dir: str = "data") -> Path:
    """Locate local dataset folder or download automatically via kagglehub."""
    if dataset_key not in DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset '{dataset_key}'. Available: {list(DATASET_CONFIGS.keys())}"
        )
    cfg = DATASET_CONFIGS[dataset_key]
    local_path = Path(data_dir) / dataset_key
    if local_path.exists() and any(local_path.rglob("*.*")):
        resolved = _resolve_dataset_root(local_path)
        print(f"[DATA] Using local dataset directory: {resolved}")
        return resolved

    print(f"[DATA] Downloading '{cfg['kaggle_slug']}' via kagglehub...")
    try:
        import kagglehub

        downloaded_path = Path(kagglehub.dataset_download(cfg["kaggle_slug"]))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download '{cfg['kaggle_slug']}' via kagglehub ({exc}). "
            f"You may manually place the extracted dataset under '{local_path}'."
        ) from exc

    resolved = _resolve_dataset_root(downloaded_path)
    print(f"[DATA] Dataset ready at: {resolved}")
    return resolved


def _collect_class_images(split_dir: Path) -> Dict[str, List[str]]:
    """Collect image paths grouped by canonical class name inside a split or root folder."""
    class_map: Dict[str, List[str]] = {}
    for class_dir in sorted(d for d in split_dir.iterdir() if _is_valid_dir(d)):
        files = sorted(
            str(p)
            for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if files:
            class_map[class_dir.name] = files
    return class_map


def _normalize_class_name(raw_name: str) -> str:
    """Normalize class directory names consistently across train/val/test folders."""
    cleaned = raw_name.strip().replace("_", " ").replace("-", " ")
    lower = cleaned.lower()
    if lower == "notumor" or lower == "no tumor":
        return "No Tumor"
    if lower in {"normal", "pneumonia"}:
        return lower.upper() if lower == "normal" else "PNEUMONIA"
    return cleaned.title()


def _merge_class_dicts(
    dicts: Sequence[Dict[str, List[str]]],
) -> Tuple[List[str], List[Tuple[str, int]]]:
    """Flatten multiple {raw_class: [paths]} dicts into sorted class_names and (path, idx)."""
    canonical_map: Dict[str, List[str]] = {}
    for d in dicts:
        for raw_cls, paths in d.items():
            cname = _normalize_class_name(raw_cls)
            canonical_map.setdefault(cname, []).extend(paths)

    class_names = sorted(canonical_map.keys())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples: List[Tuple[str, int]] = []
    for cname in class_names:
        idx = class_to_idx[cname]
        for p in canonical_map[cname]:
            samples.append((p, idx))
    return class_names, samples


def _inspect_raw_images(paths: Sequence[str], max_probe: int = 1000) -> Tuple[Dict[str, int], str]:
    """Inspect image headers to record original color modes and resolution ranges."""
    if not paths:
        return {}, "unknown"
    step = max(1, len(paths) // max_probe)
    sampled = paths[::step][:max_probe]
    modes: Counter = Counter()
    widths: List[int] = []
    heights: List[int] = []
    for p in sampled:
        try:
            with Image.open(p) as img:
                modes[img.mode] += 1
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            continue
    if not widths:
        return dict(modes), "unknown"
    summary = (
        f"Variable: W=[{min(widths)}..{max(widths)}] (median {int(np.median(widths))}), "
        f"H=[{min(heights)}..{max(heights)}] (median {int(np.median(heights))}) -> Resized to 224x224"
    )
    return dict(modes), summary


def load_dataset(
    dataset_key: str,
    data_dir: str = "data",
    seed: int = 42,
) -> PreparedDataset:
    """Download/load a dataset, inspect metadata, and create stratified Train/Val/Test splits."""
    cfg = DATASET_CONFIGS[dataset_key]
    root = _download_or_locate_dataset(dataset_key, data_dir=data_dir)
    subdirs = {d.name.lower(): d for d in root.iterdir() if _is_valid_dir(d)}

    train_dir = next((subdirs[k] for k in TRAIN_DIR_ALIASES if k in subdirs), None)
    val_dir = next((subdirs[k] for k in VAL_DIR_ALIASES if k in subdirs), None)
    test_dir = next((subdirs[k] for k in TEST_DIR_ALIASES if k in subdirs), None)

    if train_dir is not None and test_dir is not None:
        train_dict = _collect_class_images(train_dir)
        val_dict = _collect_class_images(val_dir) if val_dir is not None else {}
        test_dict = _collect_class_images(test_dir)

        val_count = sum(len(v) for v in val_dict.values())
        # Merge tiny validation folders (e.g. Chest X-Ray's 16-image val split) into train
        # before performing a stratified 80/20 Train/Val split, keeping official Test untouched.
        if val_count < 100:
            pool_dicts = [train_dict, val_dict] if val_dict else [train_dict]
            class_names, pool_samples = _merge_class_dicts(pool_dicts)
            pool_labels = np.array([lbl for _, lbl in pool_samples])
            train_samples, val_samples = train_test_split(
                pool_samples,
                test_size=0.20,
                stratify=pool_labels,
                random_state=seed,
            )
            test_class_names, test_samples = _merge_class_dicts([test_dict])
            if test_class_names != class_names:
                raise RuntimeError(
                    f"Class mismatch between train ({class_names}) and test ({test_class_names})."
                )
            split_strategy = (
                "Official Test preserved; Train (+ tiny Val if present) stratified 80/20 into Train/Val"
            )
        else:
            class_names, train_samples = _merge_class_dicts([train_dict])
            _, val_samples = _merge_class_dicts([val_dict])
            _, test_samples = _merge_class_dicts([test_dict])
            split_strategy = "Official Train / Validation / Test splits preserved"
    else:
        flat_dict = _collect_class_images(root)
        if len(flat_dict) < 2:
            raise RuntimeError(f"Expected >= 2 class folders under '{root}', found {list(flat_dict)}.")
        class_names, all_samples = _merge_class_dicts([flat_dict])
        all_labels = np.array([lbl for _, lbl in all_samples])
        train_samples, temp_samples = train_test_split(
            all_samples,
            test_size=0.30,
            stratify=all_labels,
            random_state=seed,
        )
        temp_labels = np.array([lbl for _, lbl in temp_samples])
        val_samples, test_samples = train_test_split(
            temp_samples,
            test_size=0.50,
            stratify=temp_labels,
            random_state=seed,
        )
        split_strategy = "Stratified 70% Train / 15% Validation / 15% Test"

    train_labels = np.array([lbl for _, lbl in train_samples], dtype=np.int64)
    val_labels = np.array([lbl for _, lbl in val_samples], dtype=np.int64)
    test_labels = np.array([lbl for _, lbl in test_samples], dtype=np.int64)

    all_paths = [p for p, _ in (train_samples + val_samples + test_samples)]
    raw_modes, raw_res_summary = _inspect_raw_images(all_paths)

    def _count_dict(labels_arr: np.ndarray) -> Dict[str, int]:
        counts = Counter(int(x) for x in labels_arr)
        return {cname: counts.get(idx, 0) for idx, cname in enumerate(class_names)}

    split_counts = {
        "Train": _count_dict(train_labels),
        "Validation": _count_dict(val_labels),
        "Test": _count_dict(test_labels),
    }
    total_counts = {
        cname: sum(split_counts[sp][cname] for sp in ("Train", "Validation", "Test"))
        for cname in class_names
    }

    metadata = DatasetMetadata(
        dataset_key=dataset_key,
        display_name=cfg["display_name"],
        source=cfg["source"],
        domain=cfg["domain"],
        root_path=str(root),
        target_resolution=f"{IMAGE_SIZE} x {IMAGE_SIZE}",
        target_channels=3,
        raw_color_modes=raw_modes,
        raw_resolution_summary=raw_res_summary,
        num_classes=len(class_names),
        class_names=class_names,
        total_samples=len(all_paths),
        class_counts_total=total_counts,
        split_strategy=split_strategy,
        split_counts=split_counts,
    )

    train_ds = MedicalImageDataset(train_samples, transform=get_transforms(augment=True))
    val_ds = MedicalImageDataset(val_samples, transform=get_transforms(augment=False))
    test_ds = MedicalImageDataset(test_samples, transform=get_transforms(augment=False))

    print(
        f"[DATA] {cfg['display_name']}: N={metadata.total_samples} | "
        f"Classes={class_names} | Split=(Train {len(train_ds)}, Val {len(val_ds)}, Test {len(test_ds)})"
    )
    return PreparedDataset(
        key=dataset_key,
        class_names=class_names,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        train_labels=train_labels,
        val_labels=val_labels,
        test_labels=test_labels,
        metadata=metadata,
    )


def make_dataloaders(
    prepared: PreparedDataset,
    batch_size: int = 32,
    num_workers: int = 2,
    augment_train: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for Train, Validation, and Test splits."""
    pin = torch.cuda.is_available()
    # Approach-1 feature extraction needs deterministic un-augmented training scans,
    # whereas Approach-2 End-to-End uses medical-safe augmentation on the Train split.
    train_ds = (
        prepared.train_dataset
        if augment_train
        else MedicalImageDataset(prepared.train_dataset.samples, transform=get_transforms(augment=False))
    )
    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=augment_train,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        prepared.val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        prepared.test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader


def save_dataset_metadata(
    datasets: Dict[str, PreparedDataset],
    output_dir: str = "results",
) -> None:
    """Persist exact dataset metadata to JSON and CSV for reporting."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_dict = {k: asdict(v.metadata) for k, v in datasets.items()}
    with open(out / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_dict, f, indent=2)

    rows = []
    for k, v in datasets.items():
        m = v.metadata
        rows.append(
            {
                "dataset_key": k,
                "display_name": m.display_name,
                "domain": m.domain,
                "source": m.source,
                "resolution": m.target_resolution,
                "channels": m.target_channels,
                "num_classes": m.num_classes,
                "classes": ", ".join(m.class_names),
                "total_N": m.total_samples,
                "train_N": sum(m.split_counts["Train"].values()),
                "val_N": sum(m.split_counts["Validation"].values()),
                "test_N": sum(m.split_counts["Test"].values()),
                "split_strategy": m.split_strategy,
            }
        )
    pd.DataFrame(rows).to_csv(out / "dataset_metadata.csv", index=False)


def save_augmentation_samples(
    datasets: Dict[str, PreparedDataset],
    output_path: str = "results/augmentation_samples.png",
    seed: int = 42,
) -> None:
    """Save a 300 DPI grid comparing original medical scans vs. augmented versions."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    aug_tf = get_visual_augmentation_transform()
    resize_tf = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))

    rows_data: List[Tuple[str, Image.Image]] = []
    for ds in datasets.values():
        samples_by_class: Dict[int, List[str]] = {}
        for path, lbl in ds.train_dataset.samples:
            samples_by_class.setdefault(lbl, []).append(path)
        for cls_idx in sorted(samples_by_class.keys())[:2]:
            paths = samples_by_class[cls_idx]
            chosen = paths[int(rng.integers(0, len(paths)))]
            with Image.open(chosen) as img:
                rows_data.append((f"{ds.metadata.display_name.split('(')[0].strip()}\n[{ds.class_names[cls_idx]}]", img.convert("RGB")))

    n_rows = len(rows_data)
    n_cols = 5  # Original + 4 medical-safe augmented samples
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.1 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Original (224×224 RGB)",
        "Augmented #1\n(Rot ±12°, H-Flip, Zoom/Shift)",
        "Augmented #2\n(Rot ±12°, H-Flip, Zoom/Shift)",
        "Augmented #3\n(Rot ±12°, H-Flip, Zoom/Shift)",
        "Augmented #4\n(Rot ±12°, H-Flip, Zoom/Shift)",
    ]

    for r_idx, (row_label, orig_img) in enumerate(rows_data):
        orig_resized = resize_tf(orig_img)
        axes[r_idx, 0].imshow(orig_resized)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=9, fontweight="bold")
        for c_idx in range(1, n_cols):
            aug_img = aug_tf(orig_img)
            axes[r_idx, c_idx].imshow(aug_img)
        for c_idx in range(n_cols):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold", pad=8)

    fig.suptitle(
        "Medical-Safe Data Augmentation Samples (Training Set Only — Anatomically Preserved)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out}")


def save_dataset_split_chart(
    datasets: Dict[str, PreparedDataset],
    output_path: str = "results/dataset_split.png",
) -> None:
    """Save a 300 DPI grouped/stacked bar chart illustrating Train/Val/Test class distributions."""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(7.0 * n_ds, 5.2))
    if n_ds == 1:
        axes = [axes]

    split_colors = {"Train": "#1f77b4", "Validation": "#ff7f0e", "Test": "#2ca02c"}

    for ax, ds in zip(axes, datasets.values()):
        meta = ds.metadata
        classes = meta.class_names
        x = np.arange(len(classes))
        width = 0.25

        for offset_idx, split_name in enumerate(("Train", "Validation", "Test")):
            counts = [meta.split_counts[split_name][c] for c in classes]
            bars = ax.bar(
                x + (offset_idx - 1) * width,
                counts,
                width,
                label=f"{split_name} (n={sum(counts):,})",
                color=split_colors[split_name],
                edgecolor="white",
            )
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{int(h):,}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(classes, fontsize=9.5, fontweight="bold")
        max_bar = max(
            meta.split_counts[sp][c]
            for sp in ("Train", "Validation", "Test")
            for c in classes
        )
        ax.set_ylim(0, max_bar * 1.32)
        ax.set_ylabel("Number of Images (N)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{meta.display_name}\nTotal N = {meta.total_samples:,} | {meta.num_classes} Classes",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=8.5, loc="upper center", ncol=3)

    fig.suptitle(
        "Stratified Dataset Split Distributions (Train / Validation / Test)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out}")
