"""CLI entry point for CAI3103 Comparative Study: End-to-End DL vs. DL-Based Feature Learning."""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch

from src.data_loader import (
    PreparedDataset,
    load_dataset,
    save_augmentation_samples,
    save_dataset_metadata,
    save_dataset_split_chart,
)
from src.end_to_end import run_end_to_end_training
from src.evaluate import save_metrics_and_plots
from src.feature_extractor import run_feature_learning_classifiers
from src.utils import get_device, seed_everything


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="CAI3103 Comparative Study: End-to-End Deep Learning vs. DL Feature Extraction + ML"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["chest_xray", "brain_mri", "all"],
        help="Dataset to evaluate (default: all).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["resnet50", "densenet121", "efficientnet_b0", "all"],
        help="Pre-trained CNN backbone (default: all).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum epochs for Approach-2 End-to-End training (default: 15).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (auto-reduced on CUDA OOM; default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Initial learning rate for Adam in Approach-2 (default: 1e-4).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="EarlyStopping patience on validation loss (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader worker processes (default: 2).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Local fallback root for datasets (default: data).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory for metrics, metadata, and 300 DPI plots (default: results).",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="When --dataset all --model all, run every dataset x model pair instead of the 3 required suites.",
    )
    return parser.parse_args()


def resolve_experiments(
    dataset_arg: str,
    model_arg: str,
    full_grid: bool = False,
) -> List[Tuple[str, str]]:
    """Determine the list of (dataset_key, model_name) pairs to run."""
    if dataset_arg == "all" and model_arg == "all" and not full_grid:
        # Exact 3 required project suites: Base, Bonus CNN, Bonus Dataset.
        return [
            ("chest_xray", "resnet50"),
            ("chest_xray", "densenet121"),
            ("brain_mri", "resnet50"),
        ]

    datasets = ["chest_xray", "brain_mri"] if dataset_arg == "all" else [dataset_arg]
    models = ["resnet50", "densenet121"] if model_arg == "all" else [model_arg]
    return [(d, m) for d in datasets for m in models]


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = get_device()
    if device.type == "cuda":
        print(f"[SYS] Using GPU: {torch.cuda.get_device_name(0)} (CUDA)")
    else:
        print("[SYS] Using CPU")

    experiments = resolve_experiments(args.dataset, args.model, full_grid=args.full_grid)
    unique_datasets = list(dict.fromkeys(d for d, _ in experiments))

    prepared_datasets: Dict[str, PreparedDataset] = {}
    for ds_key in unique_datasets:
        prepared_datasets[ds_key] = load_dataset(
            dataset_key=ds_key,
            data_dir=args.data_dir,
            seed=args.seed,
        )

    save_dataset_metadata(prepared_datasets, output_dir=args.output_dir)
    save_augmentation_samples(
        prepared_datasets,
        output_path=f"{args.output_dir}/augmentation_samples.png",
        seed=args.seed,
    )
    save_dataset_split_chart(
        prepared_datasets,
        output_path=f"{args.output_dir}/dataset_split.png",
    )

    all_results = []
    for idx, (ds_key, model_name) in enumerate(experiments, start=1):
        print("\n" + "=" * 76)
        print(f"EXPERIMENT {idx}/{len(experiments)}: Dataset={ds_key} | Backbone={model_name}")
        print("=" * 76)
        prepared = prepared_datasets[ds_key]

        ml_results = run_feature_learning_classifiers(
            prepared=prepared,
            model_name=model_name,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        all_results.extend(ml_results)

        e2e_result = run_end_to_end_training(
            prepared=prepared,
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            num_workers=args.num_workers,
        )
        all_results.append(e2e_result)

    summary_df = save_metrics_and_plots(all_results, output_dir=args.output_dir)

    print("\n" + "=" * 76)
    print("FINAL SUMMARY TABLE")
    print("=" * 76)
    display_cols = [
        "dataset",
        "model_display",
        "approach_label",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "training_time_sec",
    ]
    print(summary_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
