"""Generate TPM figures and tables under plots/."""

import argparse
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from common_folders import BASE_FOLD

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
sns.set_theme(
    style="whitegrid",
    font_scale=1.0,
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    },
)

# ---------------------------------------------------------------------------
# Atom type -> element mapping
# ---------------------------------------------------------------------------
ELEMENT_OF = {
    "C3": "Carbon",
    "Car": "Carbon",
    "C2": "Carbon",
    "C+": "Carbon",
    "C1": "Carbon",
    "Nam": "Nitrogen",
    "Nar": "Nitrogen",
    "Npl": "Nitrogen",
    "N3+": "Nitrogen",
    "N2": "Nitrogen",
    "Ng+": "Nitrogen",
    "N3": "Nitrogen",
    "N1": "Nitrogen",
    "Ntr": "Nitrogen",
    "Nox": "Nitrogen",
    "O2": "Oxygen",
    "O3": "Oxygen",
    "So2": "Sulfur",
    "S3": "Sulfur",
    "S2": "Sulfur",
    "F": "Halogen",
    "Cl": "Halogen",
    "Br": "Halogen",
    "I": "Halogen",
    "P": "Other",
    "B2": "Other",
}

BIN_ORDER = ["0-30", "30-50", "50-70", "70-100"]
BIN_LABELS = ["0\u201330 %", "30\u201350 %", "50\u201370 %", "70\u2013100 %"]


# Performance tiers
class Tier(TypedDict):
    title: str
    types: list[str]


TIERS: list[Tier] = [
    {
        "title": "Strong Predictors (AUC \u2265 0.84)",
        "types": ["P", "Ng+", "So2", "C+", "N3+", "Cl", "N3"],
    },
    {
        "title": "Moderate Predictors (0.78 \u2264 AUC < 0.84)",
        "types": ["O2", "F", "Nam", "Npl", "Nar", "Car", "N1", "O3", "Br"],
    },
    {
        "title": "Challenging Types (AUC < 0.78)",
        "types": ["S2", "N2", "C1", "C3", "S3", "C2"],
    },
]

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------
# Sequential palettes per tier (monochromatic)
TIER_CMAPS = {1: "Blues", 2: "Greens", 3: "Oranges"}

# Single accent colour for non-categorical plots
ACCENT = "#4878A8"
ACCENT_LIGHT = "#7FAAD0"
VAL_COLOR = "#D4714E"

FIGURES = Path(BASE_FOLD) / "plots" / "figures"


def _sequential_palette(cmap_name: str, n: int):
    cmap = plt.colormaps[cmap_name]
    return [cmap(x) for x in np.linspace(0.88, 0.30, n)]


def _save(fig, directory, name, source_data=None):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png")
    if source_data is not None:
        source_data.to_csv(directory / f"{name}_data.csv", index=False)
    plt.close(fig)
    print(f"  -> {directory / name}.png")


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------


def load_similarity_data() -> pd.DataFrame:
    csv = Path(BASE_FOLD) / "plots" / "similarity" / "atomtype_by_similarity.csv"
    df = pd.read_csv(csv)
    df["category"] = df["atom_type"].map(ELEMENT_OF)
    return df


def load_metrics() -> pd.DataFrame:
    csv = Path(BASE_FOLD) / "plots" / "metrics_data.csv"
    df = pd.read_csv(csv)
    df["Category"] = df["Atom Type"].map(ELEMENT_OF).fillna("Other")
    return df


# ---------------------------------------------------------------------------
# Similarity tier plots
# ---------------------------------------------------------------------------


def fig_similarity_tiers(df: pd.DataFrame):
    """One figure per performance tier, monochromatic bars with CI and counts."""
    for tier_idx, tier in enumerate(TIERS, 1):
        types = [t for t in tier["types"] if t in df["atom_type"].unique()]
        if not types:
            continue

        n = len(types)
        palette = _sequential_palette(TIER_CMAPS[tier_idx], n)
        x = np.arange(len(BIN_ORDER))
        width = 0.85 / n

        fig, ax = plt.subplots(figsize=(10, 5.5))
        for i, at in enumerate(types):
            aucs, cis, counts = [], [], []
            for b in BIN_ORDER:
                sub = df[(df["atom_type"] == at) & (df["bin"] == b)]
                if len(sub):
                    a = sub["auc"].values[0]
                    c = int(sub["count"].values[0])
                    aucs.append(a)
                    cis.append(_auc_ci(a, c))
                    counts.append(c)
                else:
                    aucs.append(np.nan)
                    cis.append(0)
                    counts.append(0)
            offset = (i - n / 2 + 0.5) * width
            positions = x + offset
            ax.bar(
                positions,
                aucs,
                width * 0.92,
                color=palette[i],
                edgecolor="white",
                linewidth=0.4,
                label=at,
                zorder=3,
            )
            ax.errorbar(
                positions,
                aucs,
                yerr=cis,
                fmt="none",
                ecolor="#374151",
                elinewidth=0.8,
                capsize=2,
                capthick=0.6,
                zorder=4,
            )

            for j, (pos, a, c, ci) in enumerate(zip(positions, aucs, counts, cis)):
                if not np.isnan(a) and c > 0:
                    ax.text(
                        pos,
                        min(a + ci + 0.008, 0.995),
                        f"{c}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color="#6B7280",
                        rotation=90,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS)
        ax.set_ylabel("AUC")
        ax.set_xlabel("PLI Similarity to Training Set")
        ax.set_ylim(0.50, 1.02)
        ax.set_title(tier["title"])
        ax.legend(
            ncol=min(n, 4),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            frameon=False,
        )
        sns.despine()
        fig.tight_layout()
        _save(fig, FIGURES / "similarity", f"fig_tier{tier_idx}_similarity")


def _auc_ci(auc, n, z=1.96):
    """Binomial approximation using the positive sample count."""
    se = np.sqrt(auc * (1 - auc) / max(n, 1))
    return z * se


# ---------------------------------------------------------------------------
# Delta plot: AUC change from novel to similar
# ---------------------------------------------------------------------------


def fig_delta_novel_vs_similar(df: pd.DataFrame):
    """Horizontal bars: AUC(70-100) - AUC(0-30) per atom type."""
    novel = df[df["bin"] == "0-30"].set_index("atom_type")["auc"]
    similar = df[df["bin"] == "70-100"].set_index("atom_type")["auc"]
    common = sorted(set(novel.index) & set(similar.index))
    delta = pd.Series({a: similar[a] - novel[a] for a in common}).sort_values()

    # Single color, positive = dark, negative = lighter
    colors = [ACCENT if v >= 0 else VAL_COLOR for v in delta.values]

    fig, ax = plt.subplots(figsize=(6, 7))
    y = np.arange(len(delta))
    ax.barh(y, delta.values, color=colors, edgecolor="white", linewidth=0.4, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(delta.index, fontsize=9)
    ax.axvline(0, color="#374151", linewidth=0.8, zorder=5)
    ax.set_xlabel("\u0394AUC = AUC(70\u2013100%) \u2212 AUC(0\u201330%)")
    ax.set_title("Performance Change: Novel \u2192 Similar")

    handles = [
        Patch(facecolor=ACCENT, label="Improved"),
        Patch(facecolor=VAL_COLOR, label="Decreased"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)

    sns.despine(left=True)
    delta_df = pd.DataFrame({"atom_type": delta.index, "delta_auc": delta.values})
    _save(fig, FIGURES / "similarity", "fig_delta_novel_similar", source_data=delta_df)


# ---------------------------------------------------------------------------
# AUC overview: all 26 atom types
# ---------------------------------------------------------------------------


def fig_metrics_overview(df: pd.DataFrame, directory: Path = FIGURES / "metrics"):
    """Horizontal bar chart of AUC, single colour, sorted."""
    df = df.sort_values("AUC", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(7, 7.5))
    y = np.arange(len(df))
    ax.barh(
        y, df["AUC"].values, color=ACCENT, edgecolor="white", linewidth=0.4, height=0.72
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["Atom Type"].values, fontsize=9)
    ax.set_xlabel("AUC")
    ax.set_xlim(0.55, 1.0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.05))

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(
            row["AUC"] + 0.005,
            i,
            f"n={int(row['Sample Count']):,}",
            va="center",
            fontsize=7,
            color="#6B7280",
        )

    ax.grid(False)
    sns.despine(left=True)
    _save(
        fig,
        directory,
        "fig_auc_all_types",
        source_data=df[
            ["Atom Type", "Sample Count", "AUC", "F1_Score", "Precision", "Recall"]
        ],
    )


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------


def fig_learning_curves():
    """Grid of train/val loss curves with seaborn styling."""
    logs_dir = Path(BASE_FOLD) / "logs"
    representatives = [
        "Nil",
        "Car",
        "C3",
        "Nam",
        "Nar",
        "O2",
        "O3",
        "So2",
        "F",
        "Cl",
        "N3+",
        "P",
    ]
    available = [
        (n, logs_dir / f"target_{n}_run.csv")
        for n in representatives
        if (logs_dir / f"target_{n}_run.csv").exists()
    ]
    if not available:
        print("  No training logs found.")
        return

    n = len(available)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), squeeze=False)
    for idx, (name, path) in enumerate(available):
        ax = axes[idx // ncols][idx % ncols]
        log = pd.read_csv(path)
        epochs = np.arange(len(log))

        if "loss" in log.columns:
            ax.plot(
                epochs,
                log["loss"],
                color=ACCENT,
                linewidth=1.8,
                alpha=0.85,
                label="Train",
            )
        if "val_loss" in log.columns:
            ax.plot(
                epochs,
                log["val_loss"],
                color=VAL_COLOR,
                linewidth=1.8,
                alpha=0.85,
                label="Val",
            )

        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Loss", fontsize=9)
        ax.tick_params(labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8, frameon=False)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    _save(fig, FIGURES / "learning_curves", "fig_learning_curves")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

CATEGORIES = {
    "Carbon": ["Car", "C3", "C2", "C1", "C+"],
    "Nitrogen": ["Nam", "Nar", "Npl", "N3+", "Ng+", "N3", "N2", "N1", "Ntr", "Nox"],
    "Oxygen": ["O2", "O3", "O-"],
    "Sulfur": ["S2", "S3", "So2", "Sox"],
    "Halogen": ["F", "Cl", "Br", "I"],
    "Other": ["P", "Pac", "B2", "B3"],
}
CAT_ORDER = list(CATEGORIES.keys())
ATOM_TO_CAT = {a: c for c, atoms in CATEGORIES.items() for a in atoms}


def _sort_by_category(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_cat"] = df["Category"].map({c: i for i, c in enumerate(CAT_ORDER)})
    return df.sort_values(["_cat", "Sample Count"], ascending=[True, False]).drop(
        columns="_cat"
    )


def generate_tables(df: pd.DataFrame):
    """Write markdown and LaTeX performance tables to tables/."""
    df = df.copy()
    df["Category"] = df["Atom Type"].map(ATOM_TO_CAT).fillna("Other")
    df = _sort_by_category(df)
    tables_dir = Path(BASE_FOLD) / "plots" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # --- Markdown ---
    lines = [
        "# TPM Predictor Performance Metrics",
        "",
        "| Category | Atom Type | N_train | AUC | F1 | Precision | Recall | Accuracy |",
        "|----------|-----------|---------|-----|----|-----------| -------|----------|",
    ]
    cur = None
    for _, r in df.iterrows():
        cat = r["Category"]
        lines.append(
            f"| {cat if cat != cur else ''} | {r['Atom Type']} | {r['Sample Count']:,} | "
            f"{r['AUC']:.3f} | {r['F1_Score']:.3f} | {r['Precision']:.3f} | "
            f"{r['Recall']:.3f} | {r['Accuracy']:.3f} |"
        )
        cur = cat
    lines += [
        "",
        "## Summary",
        "",
        f"- **Atom types:** {len(df)}",
        f"- **Mean AUC:** {df['AUC'].mean():.3f} (std {df['AUC'].std():.3f})",
        f"- **Mean F1:** {df['F1_Score'].mean():.3f} (std {df['F1_Score'].std():.3f})",
        f"- **Total training samples:** {df['Sample Count'].sum():,}",
        "",
    ]
    md_path = tables_dir / "performance_metrics.md"
    md_path.write_text("\n".join(lines))
    print(f"  -> {md_path}")

    # --- LaTeX ---
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Performance metrics for TPM predictor across all atom types.}",
        r"\label{tab:performance}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Category & Atom Type & N$_\text{train}$ & AUC & F1 & Precision & Recall \\",
        r"\midrule",
    ]
    cur = None
    for _, r in df.iterrows():
        cat = r["Category"]
        if cat != cur and cur is not None:
            tex.append(r"\midrule")
        n = f"{r['Sample Count']:,}".replace(",", r"\,")
        tex.append(
            f"{cat if cat != cur else ''} & {r['Atom Type']} & {n} & "
            f"{r['AUC']:.3f} & {r['F1_Score']:.3f} & "
            f"{r['Precision']:.3f} & {r['Recall']:.3f} \\\\"
        )
        cur = cat
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = tables_dir / "performance_metrics.tex"
    tex_path.write_text("\n".join(tex))
    print(f"  -> {tex_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Generate TPM figures and tables")
    parser.add_argument(
        "--example",
        action="store_true",
        help="Redraw the AUC overview from the included CSV in plots/example/",
    )
    args = parser.parse_args()
    if args.example:
        data = pd.read_csv(
            Path(BASE_FOLD) / "figures" / "metrics" / "fig_auc_all_types_data.csv"
        )
        fig_metrics_overview(data, Path(BASE_FOLD) / "plots" / "example")
        return

    print("Generating figures\n")

    try:
        df_sim = load_similarity_data()
        df_metrics = load_metrics()
    except FileNotFoundError as error:
        parser.error(
            f"Missing {error.filename}. Run validation and similarity evaluation first or use --example."
        )

    print("[similarity] Tier plots")
    fig_similarity_tiers(df_sim)

    print("[similarity] Delta novel vs similar")
    fig_delta_novel_vs_similar(df_sim)

    print("[metrics] AUC overview")
    fig_metrics_overview(df_metrics)

    print("[learning curves]")
    fig_learning_curves()

    print("[tables]")
    generate_tables(df_metrics)

    print(f"\nDone. All output in {FIGURES}/ and plots/tables/")


if __name__ == "__main__":
    main()
