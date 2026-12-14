"""Evaluation metrics, confusion matrices, learning curves, and comparative infographics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

MODEL_DISPLAY = {
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EfficientNet-B0",
}

DATASET_SHORT = {
    "chest_xray": "Chest X-Ray (Pneumonia)",
    "brain_mri": "Brain MRI (Tumor)",
}

APPROACH_ORDER = ["svm", "lr", "end_to_end"]
APPROACH_LABELS = {
    "svm": "Approach-1: SVM (Linear)",
    "lr": "Approach-1: Logistic Reg.",
    "end_to_end": "Approach-2: End-to-End DL",
}
APPROACH_COLORS = {
    "svm": "#2b5c8f",
    "lr": "#4f8bc9",
    "end_to_end": "#d95f02",
}


def compute_run_metrics(run_result: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Accuracy, Macro/Weighted Precision/Recall/F1, and Confusion Matrix."""
    y_true = np.asarray(run_result["y_true"])
    y_pred = np.asarray(run_result["y_pred"])
    class_names = run_result["class_names"]

    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    per_class = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    record = {
        "dataset": run_result["dataset"],
        "dataset_display": run_result["dataset_display"],
        "model": run_result["model"],
        "model_display": MODEL_DISPLAY.get(run_result["model"], run_result["model"]),
        "approach_key": run_result["approach_key"],
        "approach_label": run_result["approach_label"],
        "accuracy": round(acc, 6),
        "precision_macro": round(float(p_mac), 6),
        "recall_macro": round(float(r_mac), 6),
        "f1_macro": round(float(f1_mac), 6),
        "precision_weighted": round(float(p_wt), 6),
        "recall_weighted": round(float(r_wt), 6),
        "f1_weighted": round(float(f1_wt), 6),
        "feature_extraction_time_sec": round(float(run_result.get("feature_extraction_time_sec", 0.0)), 4),
        "ml_fit_time_sec": round(float(run_result.get("ml_fit_time_sec", 0.0)), 4),
        "training_time_sec": round(float(run_result["training_time_sec"]), 4),
        "epochs_ran": run_result.get("epochs_ran"),
        "best_epoch": run_result.get("best_epoch"),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class_report": per_class,
        "history": run_result.get("history"),
    }
    return record


def plot_confusion_matrix(record: Dict[str, Any], output_dir: str = "results") -> Path:
    """Save a 300 DPI confusion matrix heatmap with counts and row percentages."""
    cm = np.asarray(record["confusion_matrix"], dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{int(cm[i, j])}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.6 + 0.6 * len(record["class_names"]), 4.8 + 0.5 * len(record["class_names"])))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        cbar_kws={"label": "Row Recall (%)"},
        xticklabels=record["class_names"],
        yticklabels=record["class_names"],
        linewidths=0.8,
        linecolor="white",
        vmin=0,
        vmax=100,
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix: {DATASET_SHORT.get(record['dataset'], record['dataset'])}\n"
        f"{record['model_display']} | {record['approach_label']} | Acc={record['accuracy']*100:.2f}%",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=20, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    plt.tight_layout()

    out_path = Path(output_dir) / f"cm_{record['dataset']}_{record['model']}_{record['approach_key']}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")
    return out_path


def plot_learning_curves(record: Dict[str, Any], output_dir: str = "results") -> Path | None:
    """Save 300 DPI Train/Val Loss and Accuracy learning curves for an End-to-End run."""
    history = record.get("history")
    if not history or not history.get("epoch"):
        return None

    epochs = history["epoch"]
    best_epoch = record.get("best_epoch")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Validation Loss", color="#d95f02")
    if best_epoch:
        ax1.axvline(best_epoch, color="#2ca02c", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Loss Curve", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", linewidth=2, label="Train Accuracy", color="#1f77b4")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", linewidth=2, label="Validation Accuracy", color="#d95f02")
    if best_epoch:
        ax2.axvline(best_epoch, color="#2ca02c", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Accuracy Curve", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 102)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"End-to-End Learning Curves: {DATASET_SHORT.get(record['dataset'], record['dataset'])} — {record['model_display']}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = Path(output_dir) / f"learning_curves_{record['dataset']}_{record['model']}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")
    return out_path


def plot_all_learning_curves(records: List[Dict[str, Any]], output_dir: str = "results") -> Path | None:
    """Save a combined multi-panel learning curve figure across all End-to-End runs."""
    e2e_records = [r for r in records if r["approach_key"] == "end_to_end" and r.get("history")]
    if not e2e_records:
        return None

    n = len(e2e_records)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.8 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, rec in enumerate(e2e_records):
        h = rec["history"]
        ep = h["epoch"]
        best_ep = rec.get("best_epoch")
        title_prefix = f"{DATASET_SHORT.get(rec['dataset'], rec['dataset'])} | {rec['model_display']}"

        ax_l, ax_a = axes[idx, 0], axes[idx, 1]
        ax_l.plot(ep, h["train_loss"], marker="o", linewidth=1.8, label="Train Loss", color="#1f77b4")
        ax_l.plot(ep, h["val_loss"], marker="s", linewidth=1.8, label="Val Loss", color="#d95f02")
        if best_ep:
            ax_l.axvline(best_ep, color="#2ca02c", linestyle="--", alpha=0.8, label=f"Best ({best_ep})")
        ax_l.set_title(f"{title_prefix} — Loss", fontsize=10.5, fontweight="bold")
        ax_l.set_xlabel("Epoch", fontsize=9.5)
        ax_l.set_ylabel("Loss", fontsize=9.5)
        ax_l.grid(True, linestyle="--", alpha=0.35)
        ax_l.legend(fontsize=8.5)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)

        ax_a.plot(ep, [x * 100 for x in h["train_acc"]], marker="o", linewidth=1.8, label="Train Acc", color="#1f77b4")
        ax_a.plot(ep, [x * 100 for x in h["val_acc"]], marker="s", linewidth=1.8, label="Val Acc", color="#d95f02")
        if best_ep:
            ax_a.axvline(best_ep, color="#2ca02c", linestyle="--", alpha=0.8, label=f"Best ({best_ep})")
        ax_a.set_title(f"{title_prefix} — Accuracy", fontsize=10.5, fontweight="bold")
        ax_a.set_xlabel("Epoch", fontsize=9.5)
        ax_a.set_ylabel("Accuracy (%)", fontsize=9.5)
        ax_a.set_ylim(0, 102)
        ax_a.grid(True, linestyle="--", alpha=0.35)
        ax_a.legend(fontsize=8.5)
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

    fig.suptitle(
        "End-to-End Deep Learning Training & Validation Curves (All Experiments)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = Path(output_dir) / "learning_curves_all.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")
    return out_path


def _plot_metric_panel(ax: plt.Axes, sub_records: List[Dict[str, Any]], title: str) -> None:
    """Render grouped bar chart of Accuracy, Precision, Recall, F1 (Macro) on an axis."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision\n(Macro)"),
        ("recall_macro", "Recall\n(Macro)"),
        ("f1_macro", "F1-Score\n(Macro)"),
        ("f1_weighted", "F1-Score\n(Weighted)"),
    ]
    by_approach = {r["approach_key"]: r for r in sub_records}
    present_approaches = [a for a in APPROACH_ORDER if a in by_approach]

    x = np.arange(len(metrics))
    n_app = max(len(present_approaches), 1)
    width = 0.78 / n_app

    for i, app_key in enumerate(present_approaches):
        rec = by_approach[app_key]
        vals = [rec[m_key] * 100.0 for m_key, _ in metrics]
        offset = (i - (n_app - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=APPROACH_LABELS[app_key],
            color=APPROACH_COLORS[app_key],
            edgecolor="white",
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_comparative_charts(records: List[Dict[str, Any]], output_dir: str = "results") -> None:
    """Save per-experiment and overall grouped metric comparison bar charts (300 DPI)."""
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault((rec["dataset"], rec["model"]), []).append(rec)

    for (ds_key, model_key), sub in groups.items():
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        title = (
            f"Performance Comparison: {DATASET_SHORT.get(ds_key, ds_key)} — "
            f"{MODEL_DISPLAY.get(model_key, model_key)}"
        )
        _plot_metric_panel(ax, sub, title)
        ax.legend(frameon=True, fontsize=9, loc="lower right")
        plt.tight_layout()
        out_path = Path(output_dir) / f"comparison_{ds_key}_{model_key}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] Saved {out_path}")

    if len(groups) > 1:
        n_groups = len(groups)
        fig, axes = plt.subplots(1, n_groups, figsize=(6.8 * n_groups, 5.2), sharey=True)
        if n_groups == 1:
            axes = [axes]

        for ax, ((ds_key, model_key), sub) in zip(axes, groups.items()):
            title = f"{DATASET_SHORT.get(ds_key, ds_key)}\n({MODEL_DISPLAY.get(model_key, model_key)})"
            _plot_metric_panel(ax, sub, title)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=len(handles),
            frameon=True,
            fontsize=9.5,
        )
        fig.suptitle(
            "Comparative Study: Approach-1 (DL Features + ML) vs. Approach-2 (End-to-End DL)",
            fontsize=13,
            fontweight="bold",
            y=1.0,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.87])
        out_all = Path(output_dir) / "comparison_all_experiments.png"
        fig.savefig(out_all, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] Saved {out_all}")


def plot_training_time_comparison(records: List[Dict[str, Any]], output_dir: str = "results") -> Path:
    """Save 300 DPI stacked bar chart comparing wall-clock training times across all runs."""
    labels: List[str] = []
    feat_times: List[float] = []
    ml_times: List[float] = []
    e2e_times: List[float] = []

    for rec in records:
        ds_lbl = DATASET_SHORT.get(rec["dataset"], rec["dataset"]).split("(")[0].strip()
        m_lbl = rec["model_display"]
        app_lbl = APPROACH_LABELS[rec["approach_key"]].replace("Approach-1: ", "A1 ").replace("Approach-2: ", "A2 ")
        labels.append(f"{ds_lbl} | {m_lbl}\n{app_lbl}")

        if rec["approach_key"] == "end_to_end":
            feat_times.append(0.0)
            ml_times.append(0.0)
            e2e_times.append(rec["training_time_sec"])
        else:
            feat_times.append(rec["feature_extraction_time_sec"])
            ml_times.append(rec["ml_fit_time_sec"])
            e2e_times.append(0.0)

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.75 * len(labels))))

    ax.barh(y, feat_times, color="#4f8bc9", label="Feature Extraction (CNN Forward Pass)")
    ax.barh(y, ml_times, left=feat_times, color="#2b5c8f", label="ML Classifier Fit (SVM / LR)")
    ax.barh(y, e2e_times, color="#d95f02", label="End-to-End DL Training (All Epochs)")

    totals = [f + m + e for f, m, e in zip(feat_times, ml_times, e2e_times)]
    max_t = max(totals) if totals else 1.0
    for idx, total in enumerate(totals):
        ax.text(
            total + max_t * 0.015,
            idx,
            f"{total:.2f} s",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max_t * 1.18)
    ax.set_xlabel("Wall-Clock Training Time (seconds)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Training Time Comparison: Feature Extraction + ML vs. End-to-End Deep Learning",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    plt.tight_layout()

    out_path = Path(output_dir) / "training_time_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")
    return out_path


def save_metrics_and_plots(
    raw_results: List[Dict[str, Any]],
    output_dir: str = "results",
) -> pd.DataFrame:
    """Compute metrics for all runs, export CSV/JSON, and generate all 300 DPI plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = [compute_run_metrics(r) for r in raw_results]

    for rec in records:
        plot_confusion_matrix(rec, output_dir=output_dir)
        if rec["approach_key"] == "end_to_end":
            plot_learning_curves(rec, output_dir=output_dir)

    plot_all_learning_curves(records, output_dir=output_dir)
    plot_comparative_charts(records, output_dir=output_dir)
    plot_training_time_comparison(records, output_dir=output_dir)

    csv_columns = [
        "dataset",
        "dataset_display",
        "model",
        "model_display",
        "approach_key",
        "approach_label",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "feature_extraction_time_sec",
        "ml_fit_time_sec",
        "training_time_sec",
        "epochs_ran",
        "best_epoch",
    ]
    df = pd.DataFrame([{k: rec.get(k) for k in csv_columns} for rec in records])
    df.to_csv(out / "metrics_summary.csv", index=False)

    with open(out / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"[EVAL] Saved {out / 'metrics_summary.csv'} and {out / 'metrics_summary.json'}")
    return df
