"""Matplotlib/Seaborn plots, each saved as PNG with a one-line interpretation."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PAL = {"C": "#D1495B", "S": "#2E86AB"}
NAMES = {"C": "Churn", "S": "Stay"}
sns.set_theme(style="whitegrid", font_scale=0.95)


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def distributions(df, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, title in zip(axes, ["tenure", "MonthlyCharges", "numTechTickets"],
                              ["Months with the operator", "Monthly charges ($)",
                               "Technical tickets (fault proxy)"]):
        sns.histplot(data=df, x=col, hue="label", hue_order=["S", "C"], palette=PAL,
                     bins=24 if col != "numTechTickets" else 10, multiple="layer",
                     element="step", stat="density", common_norm=False, ax=ax)
        ax.set_title(title); ax.set_xlabel(title); ax.set_ylabel("Density")
        ax.legend(labels=["Churn", "Stay"], title="")
    return _save(fig, out_dir, "01_distributions.png")


def heatmap(df, out_dir):
    cols = {"tenure": "Tenure", "MonthlyCharges": "Monthly charges",
            "TotalCharges": "Total charges", "numTechTickets": "Tech tickets",
            "numAdminTickets": "Admin tickets", "churn_flag": "Churn (1=yes)"}
    d = df.assign(churn_flag=(df.label == "C").astype(int))[list(cols)].rename(columns=cols)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(d.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Correlation heatmap (cleaned dataset)")
    return _save(fig, out_dir, "02_correlation_heatmap.png")


def scatter(df, out_dir, rng=np.random.default_rng(0)):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for lab in ["S", "C"]:
        s = df[df.label == lab]
        ax.scatter(s.tenure + rng.uniform(-.4, .4, len(s)),
                   s.numTechTickets + rng.uniform(-.25, .25, len(s)),
                   s=7, alpha=.35, c=PAL[lab], label=NAMES[lab])
    ax.set_xlabel("Months with the operator (tenure)")
    ax.set_ylabel("Technical tickets (stand-in for dropped calls)")
    ax.set_title("Service faults vs tenure, coloured by label")
    ax.legend(markerscale=3)
    return _save(fig, out_dir, "03_scatter_faults_vs_tenure.png")


def churn_by_segment(df, col, out_dir, fname, title):
    rate = (df.assign(c=(df.label == "C")).groupby(col)["c"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(rate.index, rate.values, color="#D1495B")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xlabel("Churn rate (%)"); ax.set_title(title)
    ax.set_xlim(0, max(rate.values) * 1.2)
    return _save(fig, out_dir, fname)


def confusion(results, out_dir):
    fig, axes = plt.subplots(1, len(results), figsize=(3.4 * len(results), 3.3))
    for ax, (name, cm) in zip(axes, results.items()):
        sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
        ax.set_title(name, fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    return _save(fig, out_dir, "06_confusion_matrices.png")


def sample_scatter(sample, out_dir):
    """Scatter of the 10 cleaned sample subscribers."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab in ["S", "C"]:
        s = sample[sample.label == lab]
        ax.scatter(s.tenure_months, s.call_drops, s=70, c=PAL[lab], label=NAMES[lab],
                   edgecolor="white", zorder=3)
        for _, r in s.iterrows():
            ax.annotate(r.id, (r.tenure_months, r.call_drops), xytext=(5, 4),
                        textcoords="offset points", fontsize=8)
    ax.axhline(20, ls="--", c="grey", lw=1); ax.axvline(12, ls=":", c="grey", lw=1)
    ax.text(63, 21, "Rule 1: drops > 20", fontsize=8, ha="right", color="grey")
    ax.text(12.8, 2, "Rule 2: tenure < 12", fontsize=8, color="grey")
    ax.set_xlabel("Months with the operator"); ax.set_ylabel("Dropped calls per month")
    ax.set_title("Sample: dropped calls vs tenure (r = -0.54)")
    ax.legend()
    return _save(fig, out_dir, "00_sample_scatter.png")
