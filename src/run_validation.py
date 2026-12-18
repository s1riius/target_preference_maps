import argparse
import os
import pickle
import random
from collections import Counter
from pathlib import Path

import keras
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from absl import logging as absl_logging
from adjustText import adjust_text
from matplotlib.ticker import LogFormatter
from scipy.stats import pearsonr
from sklearn.metrics import classification_report, roc_auc_score

import common_folders
from ligand_specification import LIGAND_TYPES_WNIL
from train_model import create_model, pad_distances

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def remove_imbalance(x1, x2, y, one_vs_all, rmv_nil=True):
    """
    Balance positive (==one_vs_all) vs negative samples.
    """
    if rmv_nil:
        ind_nil = y != len(LIGAND_TYPES_WNIL) - 1

        x1 = [x for x, y_i in zip(x1, ind_nil) if y_i]
        x2 = [x for x, y_i in zip(x2, ind_nil) if y_i]
        y = y[ind_nil]

    pos = [i for i, label in enumerate(y) if label == one_vs_all]
    neg = [i for i, label in enumerate(y) if label != one_vs_all]
    m = min(len(neg), max(len(pos), 5000))
    sel = pos + np.random.RandomState(0).choice(neg, m, replace=False).tolist()
    np.random.RandomState(0).shuffle(sel)
    return (
        [x1[i] for i in sel],
        [x2[i] for i in sel],
        [0 if y[i] == one_vs_all else 1 for i in sel],
    )


def load_atomtype_data(data, maxlen, one_vs_all):
    """
    Returns padded arrays and true labels.
    """
    x1 = data["distances"]
    x2 = data["protein_types"]
    y = np.array(data["targets"])

    print(
        f'"one_vs_all" samples for {LIGAND_TYPES_WNIL[one_vs_all]}:',
        (np.array(y) == one_vs_all).sum(),
    )
    x1_bal, x2_bal, y_bal = remove_imbalance(x1, x2, y, one_vs_all)
    if not y_bal:
        return None, None, None

    y_true = np.array(y_bal)

    x1_pad = pad_distances(x1_bal, length=maxlen, from_array=True)
    x2_pad = keras.preprocessing.sequence.pad_sequences(
        np.array(x2_bal, dtype=object), maxlen=maxlen, padding="post", truncating="post"
    )
    return x1_pad, x2_pad, y_true


def evaluate_atomtype_models(data, dataset_name, model_fold, min_num_samples=30):
    """
    Evaluate one-vs-all models for each atom type.
    """
    total_types = len(LIGAND_TYPES_WNIL)
    maxlen = common_folders.MAXLEN
    plots = Path(common_folders.BASE_FOLD) / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    all_labels = []
    all_p, all_r, all_f1, all_auc, all_acc, counts = [], [], [], [], [], []

    for target in range(total_types):
        wpath = os.path.join(model_fold, f"weights_{LIGAND_TYPES_WNIL[target]}.h5")
        if not os.path.exists(wpath):
            print(f"[{dataset_name}] no weights for {target}, skip")
            continue

        x1, x2, y_true = load_atomtype_data(data, maxlen, target)
        if y_true is None:
            print(f"[{dataset_name}] skip {LIGAND_TYPES_WNIL[target]}")
            continue

        # Build and load model
        model = create_model(dropout_rate=0.0)
        model.load_weights(wpath)

        # Inference
        y_proba = model.predict([x1, x2], verbose=0)

        y_pred = (y_proba[:, 0] >= 0.5).astype(int)
        pos_prob = y_proba[:, 0]

        # Visualize distribution
        plt.hist(
            pos_prob[y_true == 0],
            alpha=0.3,
            bins=20,
            label="pred for class at gt labels",
            density=True,
        )
        plt.hist(
            pos_prob[y_true == 1],
            alpha=0.3,
            bins=20,
            label="pred for class at other labels",
            density=True,
        )
        plt.legend()
        plt.savefig(plots / f"{dataset_name}_dist_{LIGAND_TYPES_WNIL[target]}.png")
        plt.close()

        # Get indices of positive and negative samples
        pos_indices = np.arange(len(y_true))[y_true == 0]
        neg_indices = np.arange(len(y_true))[y_true == 1]
        num_pos = len(pos_indices)
        num_neg = len(neg_indices)

        print(f"number of samples for {LIGAND_TYPES_WNIL[target]}:", num_pos)

        if num_pos < min_num_samples:
            continue

        # Calculate AUC on all data
        try:
            auc = roc_auc_score(1 - y_true, pos_prob)
        except ValueError:
            auc = np.nan

        # Pair all positives with disjoint groups of negatives.
        if num_neg > num_pos:
            n_iterations = num_neg // num_pos
            neg_indices = neg_indices[np.random.permutation(len(neg_indices))]
            group_p = []
            group_r = []
            group_f1 = []
            accuracy = []
            for i in range(n_iterations):
                # Get a balanced subset of negative samples
                subset_neg_indices = neg_indices[i * num_pos : (i + 1) * num_pos]
                # Combine with all positive samples
                balanced_indices = np.concatenate([pos_indices, subset_neg_indices])

                # Get balanced subset of ground truth and predictions
                balanced_y_true = (
                    1 - y_true[balanced_indices]
                )  # class 0 is positive sample
                balanced_y_pred = y_pred[balanced_indices]

                # Calculate metrics on balanced subset
                report = classification_report(
                    balanced_y_true, balanced_y_pred, output_dict=True
                )
                group_p.append(report["1"]["precision"])
                group_r.append(report["1"]["recall"])
                group_f1.append(report["1"]["f1-score"])
                accuracy.append((balanced_y_true == balanced_y_pred).mean())

            # Average across balanced groups.
            p = np.mean(group_p)
            r = np.mean(group_r)
            f1 = np.mean(group_f1)
            accuracy = np.mean(accuracy)
        else:
            # If already balanced, just use standard classification report
            report = classification_report(1 - y_true, y_pred, output_dict=True)
            p = report["1"]["precision"]
            r = report["1"]["recall"]
            f1 = report["1"]["f1-score"]
            accuracy = np.mean(np.equal(1 - y_true, y_pred))

        all_labels.append(LIGAND_TYPES_WNIL[target])
        all_p.append(p)
        all_r.append(r)
        all_f1.append(f1)
        all_auc.append(auc)
        all_acc.append(accuracy)
        counts.append(num_pos)

    return all_labels, all_p, all_r, all_f1, all_auc, all_acc, counts


def save_metrics_to_csv(metrics_data, labels, x_counts, output_dir):
    """
    Save metrics data to CSV for future reuse.

    Parameters:
    -----------
    metrics_data : dict
        Dictionary with metric names and their values
    labels : list
        Class labels
    x_counts : list
        Number of training samples for each class
    output_dir : str
        Directory to save the CSV file
    """
    # Create a comprehensive DataFrame with all metrics
    data = {"Atom Type": labels, "Sample Count": x_counts}

    # Add each metric as a column
    for metric_name, values in metrics_data.items():
        data[metric_name] = values

    # Create DataFrame and sort by sample count
    df = pd.DataFrame(data)
    df = df.sort_values("Sample Count")

    # Save to CSV
    csv_path = os.path.join(output_dir, "metrics_data.csv")
    df.to_csv(csv_path, index=False)


def plot_metric_vs_size(x_counts, y_values, labels, metric_name, output_path):
    """
    Plot one metric vs sample size with enhanced styling and layout,
    and improved text label anti-collision.

    Parameters:
    -----------
    x_counts : list
        Number of training samples for each class
    y_values : list
        Metric values for each class
    labels : list
        Class labels
    metric_name : str
        Name of the metric being plotted
    output_path : str
        Path to save the output plot
    """
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        }
    )

    # Create DataFrame for plotting
    df = pd.DataFrame(
        {"Sample Count": x_counts, metric_name: y_values, "Label": labels}
    )

    # Create atom type labels with sample counts
    df["Display Label"] = df["Label"]

    # Sort by sample count for better visualization
    df = df.sort_values("Sample Count")

    # Create figure and axes with appropriate size - make it even larger
    fig, ax = plt.subplots(figsize=(16, 11))

    # Create a sequential color palette
    num_points = len(df)
    color_map = plt.cm.Blues_r
    colors = [
        color_map(0.3 + 0.6 * i / (num_points - 1 if num_points > 1 else 1))
        for i in range(num_points)
    ]

    # Create scatter plot with custom styling
    ax.scatter(
        df["Sample Count"],
        df[metric_name],
        s=300,
        c=colors,
        edgecolor="white",
        linewidth=2.5,
        alpha=0.9,
        zorder=5,
    )

    # Set logarithmic x-scale with proper formatting
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(LogFormatter(labelOnlyBase=False))

    # Add regression line if we have enough data points
    df_nonan = df.dropna(subset=[metric_name])
    if len(df_nonan) > 2:
        x_log = np.log10(df_nonan["Sample Count"])
        y = df_nonan[metric_name]
        z = np.polyfit(x_log, y, 1)
        p = np.poly1d(z)
        corr, pval = pearsonr(x_log, y)
        x_smooth = np.logspace(
            np.log10(df_nonan["Sample Count"].min() * 0.9),
            np.log10(df_nonan["Sample Count"].max() * 1.1),
            100,
        )
        y_smooth = p(np.log10(x_smooth))
        ax.plot(
            x_smooth,
            y_smooth,
            linestyle="--",
            color="#2C3E50",
            linewidth=3,
            label=f"Trend line (r={corr:.2f}, p={pval:.3f})",
            zorder=4,
        )

    # Add markers for each data point
    for idx, row in df.iterrows():
        ax.plot(
            row["Sample Count"],
            row[metric_name],
            "o",
            ms=12,
            color="white",
            mec="#2C3E50",
            mew=2,
            alpha=1.0,
            zorder=7,
        )

    # Create text annotations close to points
    texts = []

    # Calculate minimal offsets to keep labels close to points
    y_data_range = df[metric_name].max() - df[metric_name].min()
    if y_data_range == 0:
        y_data_range = 1

    for i, (idx, row) in enumerate(df.iterrows()):
        x_pos = row["Sample Count"]
        y_pos = row[metric_name]

        # Very small initial offset - just enough to not overlap the point
        # Horizontal: slightly to the right of the point
        text_x = x_pos * 1.05  # Very close to the point

        # Vertical: minimal alternating offset
        y_offset = (i % 2 - 0.5) * y_data_range * 0.01  # Much smaller offset
        text_y = y_pos + y_offset

        t = ax.text(
            text_x,
            text_y,
            row["Display Label"],
            fontsize=12,  # Smaller font for less space
            fontweight="bold",
            ha="left",
            va="center",
            bbox={
                "facecolor": "white",
                "alpha": 0.95,
                "boxstyle": "round,pad=0.3",  # Smaller padding
                "edgecolor": "#2C3E50",
                "linewidth": 1,
            },
            zorder=8,
        )
        texts.append(t)

    # Conservative adjust_text parameters to keep labels close to points
    adjust_text(
        texts,
        ax=ax,
        arrowprops={
            "arrowstyle": "->",
            "color": "#2C3E50",
            "lw": 1.2,
            "shrinkA": 5,  # Reduced shrinkA
            "shrinkB": 2,
            "alpha": 0.7,
        },
        expand=(1.2, 1.2),
        force_static=(0.3, 0.3),
        force_text=(0.8, 0.8),
        iter_lim=500,
    )

    # Improve axes labels and title
    ax.set_xlabel(
        "Number of Training Samples (log scale)", fontsize=18, fontweight="bold"
    )
    ax.set_ylabel(metric_name, fontsize=18, fontweight="bold")
    ax.set_title(
        f"{metric_name} vs. Training Sample Size",
        fontsize=20,
        fontweight="bold",
        pad=20,
    )

    # Enhance the grid
    ax.grid(True, linestyle="--", alpha=0.2, which="both", color="#8395a7")

    # Format tick labels
    ax.tick_params(axis="both", which="major", labelsize=16)

    # Set background color
    ax.set_facecolor("#f8f9fa")
    fig.set_facecolor("#ffffff")

    # Add legend
    if len(df_nonan) > 2:
        ax.legend(
            loc="upper center",
            fontsize=16,
            framealpha=0.95,
            facecolor="white",
            edgecolor="#2C3E50",
        )

    # Add border to the plot
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#2C3E50")
        spine.set_linewidth(1)

    # Set y-axis limits with more space for labels
    if metric_name in ["AUC", "Precision", "Recall", "F1 Score", "Accuracy"]:
        y_min = max(0, df[metric_name].min() - 0.05)
        y_max_data = min(1.0, df[metric_name].max())
        y_max = min(1.05, y_max_data + 0.05)
    else:
        margin = (df[metric_name].max() - df[metric_name].min()) * 0.20
        y_min = df[metric_name].min() - margin
        y_max = df[metric_name].max() + margin

    y_min = max(0, y_min) if df[metric_name].min() >= 0 else y_min

    # Add more space at the top for labels but keep reasonable margins
    y_span = y_max - y_min
    y_max += y_span * 0.15  # Moderate top margin
    if metric_name in ["AUC", "Precision", "Recall", "F1 Score", "Accuracy"]:
        y_max = min(1.05, y_max)
    ax.set_ylim(y_min, y_max)

    # Moderate extension of x-axis limits
    x_min = df["Sample Count"].min() * 0.8
    x_max = df["Sample Count"].max() * 1.8  # Reduced right margin
    ax.set_xlim(x_min, x_max)

    # Add reference lines
    if metric_name in ["AUC", "Precision", "Recall", "F1 Score", "Accuracy"]:
        ax.axhline(y=1.0, color="#95a5a6", linestyle=":", alpha=0.5)
        if metric_name in ["AUC", "Accuracy"]:
            ax.axhline(y=0.5, color="#95a5a6", linestyle=":", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {metric_name} plot to {output_path}")

    return df


def plot_all_metrics(x_counts, labels, metrics_data, output_dir):
    """
    Plot all metrics vs sample size and create a summary figure.

    Parameters:
    -----------
    x_counts : list
        Number of training samples for each class
    labels : list
        Class labels
    metrics_data : dict
        Dictionary with metric names and their values
    output_dir : str
        Directory to save the output plots
    """
    # Create individual plots
    individual_paths = []
    for metric_name, y_vals in metrics_data.items():
        out_path = os.path.join(
            output_dir, f"{metric_name.lower().replace(' ', '_')}_vs_size.png"
        )
        plot_metric_vs_size(x_counts, y_vals, labels, metric_name, out_path)
        individual_paths.append(out_path)

    # Create a summary figure with all metrics side by side
    create_summary_figure(metrics_data, labels, x_counts, output_dir)
    save_metrics_to_csv(metrics_data, labels, x_counts, output_dir)

    return individual_paths


def create_summary_figure(metrics_data, labels, x_counts, output_dir):
    """
    Create a summary figure with all metrics in a grid layout.

    Parameters:
    -----------
    metrics_data : dict
        Dictionary with metric names and their values
    labels : list
        Class labels
    x_counts : list
        Number of training samples for each class
    output_dir : str
        Directory to save the output plots
    """
    plt.style.use("seaborn-v0_8-whitegrid")

    # Create DataFrame for plotting
    df_list = []
    for metric_name, y_vals in metrics_data.items():
        temp_df = pd.DataFrame(
            {
                "Sample Count": x_counts,
                "Value": y_vals,
                "Label": labels,
                "Metric": metric_name,
            }
        )
        df_list.append(temp_df)

    df = pd.concat(df_list, ignore_index=True)

    # Create display labels with sample counts
    df["Display Label"] = df[
        "Label"
    ]  # + ' (' + df['Sample Count'].astype(int).astype(str) + ')'

    # Create a figure with subplots
    n_metrics = len(metrics_data)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows), sharex=True)
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    # Create a custom color palette
    cmap = sns.color_palette("viridis", as_cmap=True)

    # Plot each metric
    for i, (metric_name, y_vals) in enumerate(metrics_data.items()):
        ax = axes[i]

        # Filter data for this metric
        metric_df = df[df["Metric"] == metric_name].sort_values("Sample Count")

        # Normalize colors based on metric values
        norm = plt.Normalize(metric_df["Value"].min(), metric_df["Value"].max())
        colors = [cmap(norm(value)) for value in metric_df["Value"]]

        # Create scatter plot
        ax.scatter(
            metric_df["Sample Count"],
            metric_df["Value"],
            s=120,
            c=colors,
            edgecolor="white",
            linewidth=1.0,
            alpha=0.9,
        )

        # Add regression line if possible
        if len(metric_df) > 2:
            x_log = np.log10(metric_df["Sample Count"])
            y = metric_df["Value"]

            z = np.polyfit(x_log, y, 1)
            p = np.poly1d(z)

            x_smooth = np.logspace(
                np.log10(metric_df["Sample Count"].min() * 0.9),
                np.log10(metric_df["Sample Count"].max() * 1.1),
                100,
            )
            y_smooth = p(np.log10(x_smooth))

            ax.plot(x_smooth, y_smooth, linestyle="--", color="#FF5722", linewidth=2.0)

        # Configure axis
        ax.set_xscale("log")
        ax.set_title(metric_name, fontsize=14, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)

        # Calculate better y-axis limits with margins
        if metric_name in ["AUC", "Precision", "Recall", "F1 Score", "Accuracy"]:
            y_min = max(0, metric_df["Value"].min() - 0.05)  # Margin at bottom
            y_max = min(1.05, metric_df["Value"].max() + 0.05)  # Margin at top
            if y_min == 0:  # If we're at the bottom, add a bit more margin
                y_min = 0.05
        else:
            # For other metrics, add percentage margins
            margin = (metric_df["Value"].max() - metric_df["Value"].min()) * 0.15
            y_min = metric_df["Value"].min() - margin
            y_max = metric_df["Value"].max() + margin
            y_min = max(0, y_min)  # Ensure we don't go below 0 for positive metrics

        ax.set_ylim(y_min, y_max)

        # Add reference lines for metrics with range 0-1
        if metric_name in ["AUC", "Precision", "Recall", "F1 Score", "Accuracy"]:
            ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
            ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.3)  # Random baseline

        # Only add y-label to the leftmost plots
        if i % n_cols == 0:
            ax.set_ylabel("Value", fontsize=12, fontweight="bold")

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    # Add common x-label
    fig.text(
        0.5,
        0.01,
        "Number of Training Samples (log scale)",
        ha="center",
        fontsize=14,
        fontweight="bold",
    )

    # Add main title
    fig.suptitle(
        "Performance Metrics vs. Training Sample Size",
        fontsize=16,
        fontweight="bold",
        y=0.99,
    )

    # Adjust layout
    plt.tight_layout(rect=(0, 0.03, 1, 0.97))

    # Save the figure
    output_path = os.path.join(output_dir, "all_metrics_summary.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved summary plot to {output_path}")

    return df


def plot_losses(folder, plot_fold, at_ty=52, metric="loss", figsize=(12, 8)):
    """
    Create a train vs validation loss plot.
    """
    # Read and combine data
    log_file = os.path.join(folder, f"target_{at_ty}_run.csv")
    df = pd.read_csv(log_file)

    # Create the plot with enhanced styling
    plt.figure(figsize=figsize)
    plt.style.use("seaborn-v0_8-whitegrid")  # Use a clean style

    # Plot training and validation metrics
    epochs = range(1, len(df) + 1)

    plt.plot(
        epochs,
        df[metric].values,
        linewidth=2.0,
        color="#2E86AB",
        label=f"Training {metric.capitalize()}",
        marker="o",
        markersize=4,
        markevery=max(1, len(epochs) // 20),
    )  # Show markers every ~5% of points

    plt.plot(
        epochs,
        df[f"val_{metric}"].values,
        linewidth=2.0,
        color="#A23B72",
        label=f"Validation {metric.capitalize()}",
        marker="s",
        markersize=4,
        markevery=max(1, len(epochs) // 20),
    )

    # Enhance the plot appearance
    plt.title(
        f"{metric.capitalize()} Curves - {at_ty}",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Epoch", fontsize=14, fontweight="medium")
    plt.ylabel(f"{metric.capitalize()}", fontsize=14, fontweight="medium")

    # Customize legend
    plt.legend(
        loc="upper right",
        frameon=True,
        fancybox=True,
        shadow=True,
        fontsize=12,
        framealpha=0.9,
    )

    # Add grid for better readability
    plt.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Set axis limits with some padding
    y_min = min(df[metric].min(), df[f"val_{metric}"].min())
    y_max = max(df[metric].max(), df[f"val_{metric}"].max())
    y_padding = (y_max - y_min) * 0.05
    plt.ylim(y_min - y_padding, y_max + y_padding)

    plt.minorticks_on()
    plt.tight_layout()

    # Add some statistics as text on the plot
    train_min = df[metric].min()
    val_min = df[f"val_{metric}"].min()
    train_final = df[metric].iloc[-1]
    val_final = df[f"val_{metric}"].iloc[-1]

    stats_text = f"Final: Train={train_final:.4f}, Val={val_final:.4f}\n"
    stats_text += f"Best: Train={train_min:.4f}, Val={val_min:.4f}"

    plt.text(
        0.02,
        0.98,
        stats_text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        fontsize=10,
    )

    # Save the plot with high DPI
    os.makedirs(plot_fold, exist_ok=True)
    plt.savefig(
        os.path.join(plot_fold, f"{metric}_{at_ty}.png"),
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close()

    return df


def main() -> None:
    absl_logging.set_verbosity(absl_logging.ERROR)
    base = Path(common_folders.BASE_FOLD)
    log_fold = base / "logs"
    output_dir = base / "plots"
    parser = argparse.ArgumentParser(description="Evaluate trained TPM classifiers")
    parser.add_argument(
        "--model_fold", default="model_base", help="Same directory as for retrain"
    )
    model_dir = Path(common_folders.MODEL_FOLD_BASE) / parser.parse_args().model_fold
    if not any(model_dir.glob("weights_*.h5")):
        raise SystemExit(f"No model weights found in {model_dir}. Run retrain first.")
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in log_fold.glob("target_*_run.csv"):
        plot_losses(log_fold, plot_fold=output_dir, at_ty=path.name.split("_")[1])

    with (base / "train_all.pickle").open("rb") as f:
        train_counts = Counter(pickle.load(f)["targets"])
    with (base / "test_all.pickle").open("rb") as f:
        test_data = pickle.load(f)

    labels, precisions, recalls, f1_scores, aucs, accs, _ = evaluate_atomtype_models(
        data=test_data, dataset_name="test", model_fold=model_dir
    )
    if not labels:
        raise SystemExit(
            "No atom types with weights and at least 30 positive test samples."
        )
    x_counts = [train_counts[LIGAND_TYPES_WNIL.index(lbl)] for lbl in labels]
    metrics_data = {
        "Precision": precisions,
        "Recall": recalls,
        "F1_Score": f1_scores,
        "AUC": aucs,
        "Accuracy": accs,
    }

    # Plot all metrics
    plot_all_metrics(x_counts, labels, metrics_data, output_dir)


if __name__ == "__main__":
    main()
