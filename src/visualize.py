"""
visualize.py
------------
Optional exploratory data analysis (EDA) plots, produced before modeling,
to support the results (as suggested in the assignment brief).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_balance(df, output_dir):
    fig, ax = plt.subplots(figsize=(4, 4))
    counts = df["jam_event"].value_counts().sort_index()
    ax.bar(["No Jam", "Jam"], counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}\n({v / counts.sum():.2%})", ha="center", va="bottom")
    ax.set_title("Class balance: jam_event")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/eda_class_balance.png", dpi=150)
    plt.close(fig)


def plot_gap_by_jam(df, output_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(data=df, x="jam_event", y="gap_to_prev_bag_mm", ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Jam", "Jam"])
    ax.set_xlabel("")
    ax.set_ylabel("Gap to previous bag (mm)")
    ax.set_title("Bag spacing vs. jam occurrence")
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/eda_gap_vs_jam.png", dpi=150)
    plt.close(fig)


def plot_rigidity_weight_by_jam(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    sns.boxplot(data=df, x="jam_event", y="bag_rigidity_factor", ax=axes[0])
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No Jam", "Jam"])
    axes[0].set_xlabel("")
    axes[0].set_title("Bag rigidity vs. jam")

    sns.boxplot(data=df, x="jam_event", y="bag_weight_kg", ax=axes[1])
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No Jam", "Jam"])
    axes[1].set_xlabel("")
    axes[1].set_title("Bag weight vs. jam")

    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/eda_rigidity_weight_vs_jam.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(X_numeric, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = X_numeric.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation heatmap of numeric features")
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)
