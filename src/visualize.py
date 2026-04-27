"""
visualize.py
------------
Generate and save all charts:
  1. Spam vs Ham distribution (bar chart)
  2. Confusion matrix (heatmap)
  3. Metrics comparison (bar chart)
  4. Training loss curve
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


# ── consistent style across all plots ──────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor" : "white",
    "axes.facecolor"   : "#f8f8f8",
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "font.family"      : "sans-serif",
    "axes.titlesize"   : 14,
    "axes.labelsize"   : 12,
})

COLORS = {
    "ham"      : "#3B8BD4",   # blue
    "spam"     : "#D85A30",   # coral
    "correct"  : "#1D9E75",   # teal
    "wrong"    : "#E24B4A",   # red
    "bar"      : "#534AB7",   # purple
}


def save(fig, filename: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved → {path}")


# ── 1. Class distribution ───────────────────────────────────────────────────
def plot_distribution(y_train, y_test, output_dir: str = "outputs") -> None:
    import pandas as pd
    y_all = pd.concat([pd.Series(y_train), pd.Series(y_test)])
    counts = y_all.value_counts().sort_index()
    labels = ["Ham (real)", "Spam"]
    colors = [COLORS["ham"], COLORS["spam"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Email class distribution", pad=12)
    ax.set_ylabel("Number of emails")
    ax.set_ylim(0, max(counts.values) * 1.2)
    save(fig, "1_distribution.png", output_dir)


# ── 2. Confusion matrix ─────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, output_dir: str = "outputs") -> None:
    labels = [["True Ham\n(correct)", "False Spam\n(wrong)"],
              ["False Ham\n(wrong)",  "True Spam\n(correct)"]]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=False, fmt="d", cmap="Blues",
        linewidths=2, linecolor="white",
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham",    "Actual Spam"],
        ax=ax,
    )
    # write custom cell text
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j + 0.5, i + 0.4, str(cm[i, j]),
                    ha="center", va="center", fontsize=16, fontweight="bold", color=color)
            ax.text(j + 0.5, i + 0.65, labels[i][j],
                    ha="center", va="center", fontsize=8, color=color)
    ax.set_title("Confusion matrix", pad=12)
    save(fig, "2_confusion_matrix.png", output_dir)


# ── 3. Metrics bar chart ────────────────────────────────────────────────────
def plot_metrics(metrics: dict, output_dir: str = "outputs") -> None:
    names  = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [
        metrics["accuracy"]  * 100,
        metrics["precision"] * 100,
        metrics["recall"]    * 100,
        metrics["f1_score"]  * 100,
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(names, values, color=COLORS["bar"], height=0.5, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(val - 1.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", ha="right", va="center",
                fontsize=11, fontweight="bold", color="white")
    ax.set_xlim(90, 101)
    ax.set_xlabel("Score (%)")
    ax.set_title("Model performance metrics", pad=12)
    save(fig, "3_metrics.png", output_dir)


# ── 4. Training loss curve ──────────────────────────────────────────────────
def plot_loss_curve(model, output_dir: str = "outputs") -> None:
    if not hasattr(model, "loss_curve_"):
        print("[visualize] No loss curve available — skipping")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(model.loss_curve_, color=COLORS["bar"], linewidth=2, label="Training loss")
    if hasattr(model, "validation_scores_"):
        ax2 = ax.twinx()
        ax2.plot(model.validation_scores_, color=COLORS["correct"],
                 linewidth=2, linestyle="--", label="Validation score")
        ax2.set_ylabel("Validation accuracy", color=COLORS["correct"])
        ax2.tick_params(axis="y", labelcolor=COLORS["correct"])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss", color=COLORS["bar"])
    ax.tick_params(axis="y", labelcolor=COLORS["bar"])
    ax.set_title("MLP training loss curve", pad=12)
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    save(fig, "4_loss_curve.png", output_dir)


# ── run all plots ───────────────────────────────────────────────────────────
def run_visualization(model, metrics: dict, y_train, y_test,
                      output_dir: str = "outputs") -> None:
    print("\n[visualize] Generating charts …")
    plot_distribution(y_train, y_test, output_dir)
    plot_confusion_matrix(metrics["confusion_matrix"], output_dir)
    plot_metrics(metrics, output_dir)
    plot_loss_curve(model, output_dir)
    print("[visualize] All charts saved ✓")