"""Week 03 - Generate performance metric graphs from training results.

Creates visualizations for precision, recall, mAP, and loss curves.
Saves images to week03/metrics_graphs/
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics() -> None:
    """Generate performance metric graphs from training results."""
    base_dir = Path(__file__).resolve().parent
    results_csv = Path(__file__).resolve().parents[1] / "runs" / "detect" / "train" / "results.csv"
    output_dir = base_dir / "metrics_graphs"

    os.makedirs(output_dir, exist_ok=True)

    if not results_csv.exists():
        print(f"Results file not found: {results_csv}")
        print("Make sure training has been run first.")
        return

    df = pd.read_csv(results_csv)
    print(f"Loaded {len(df)} epochs from {results_csv}")

    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Precision and Recall across epochs
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["epoch"], df["metrics/precision(B)"], marker="o", linewidth=2.5, label="Precision", color="#2E86AB")
    ax.plot(df["epoch"], df["metrics/recall(B)"], marker="s", linewidth=2.5, label="Recall", color="#A23B72")
    ax.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Precision and Recall Over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(output_dir / "01_precision_recall.png", dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_dir / '01_precision_recall.png'}")
    plt.close()

    # 2. mAP@0.5 and mAP@0.5:0.95
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["epoch"], df["metrics/mAP50(B)"], marker="o", linewidth=2.5, label="mAP@0.5", color="#F18F01")
    ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], marker="s", linewidth=2.5, label="mAP@0.5:0.95", color="#C73E1D")
    ax.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("mAP Score", fontsize=12, fontweight="bold")
    ax.set_title("Mean Average Precision (mAP) Over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(output_dir / "02_map_scores.png", dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_dir / '02_map_scores.png'}")
    plt.close()

    # 3. Training Loss (box, cls, dfl)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["epoch"], df["train/box_loss"], marker="o", linewidth=2.5, label="Box Loss", color="#06A77D")
    ax.plot(df["epoch"], df["train/cls_loss"], marker="s", linewidth=2.5, label="Classification Loss", color="#D62828")
    ax.plot(df["epoch"], df["train/dfl_loss"], marker="^", linewidth=2.5, label="DFL Loss", color="#8338EC")
    ax.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("Loss Value", fontsize=12, fontweight="bold")
    ax.set_title("Training Loss Over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "03_training_loss.png", dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_dir / '03_training_loss.png'}")
    plt.close()

    # 4. Validation Loss
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["epoch"], df["val/box_loss"], marker="o", linewidth=2.5, label="Val Box Loss", color="#06A77D")
    ax.plot(df["epoch"], df["val/cls_loss"], marker="s", linewidth=2.5, label="Val Classification Loss", color="#D62828")
    ax.plot(df["epoch"], df["val/dfl_loss"], marker="^", linewidth=2.5, label="Val DFL Loss", color="#8338EC")
    ax.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("Loss Value", fontsize=12, fontweight="bold")
    ax.set_title("Validation Loss Over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "04_validation_loss.png", dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_dir / '04_validation_loss.png'}")
    plt.close()

    # 5. Final Metrics Summary (Bar chart)
    final_row = df.iloc[-1]
    metrics_names = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    metrics_values = [
        final_row["metrics/precision(B)"],
        final_row["metrics/recall(B)"],
        final_row["metrics/mAP50(B)"],
        final_row["metrics/mAP50-95(B)"],
    ]
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Final Epoch Metrics Summary", fontsize=14, fontweight="bold")
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis="y")

    for i, (bar, val) in enumerate(zip(bars, metrics_values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    plt.xticks(fontsize=11)
    plt.tight_layout()
    plt.savefig(output_dir / "05_final_metrics.png", dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_dir / '05_final_metrics.png'}")
    plt.close()

    print(f"\n✅ All graphs saved to: {output_dir}")


if __name__ == "__main__":
    plot_metrics()
