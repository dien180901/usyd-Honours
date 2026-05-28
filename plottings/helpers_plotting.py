

from __future__ import annotations

import math
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create a folder if it does not exist and return it as a Path."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_current_figure(output_path: str | Path, *, dpi: int = 300, tight: bool = True) -> Path:
    """Save the current Matplotlib figure and close it."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if tight:
        plt.tight_layout()

    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def require_columns(df: pd.DataFrame, required_columns: Iterable[str], source: str | Path) -> None:
    """Raise a helpful error if a DataFrame is missing required columns."""
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Compute numerator / denominator, returning NaN when denominator is zero."""
    return pd.Series(
        np.where(denominator != 0, numerator / denominator, np.nan),
        index=numerator.index,
    )


def read_sets(source: str | Path, *, numeric_only: bool = False) -> list[list[int] | list[str]]:
    """Read one set per line from a local file or URL.

    Args:
        source: Local file path or URL.
        numeric_only: If True, extract integers with regex. If False, split by
            whitespace and try to convert tokens to integers.

    Returns:
        A list of sets represented as Python lists.
    """
    source_str = str(source)

    if source_str.startswith(("http://", "https://")):
        with urllib.request.urlopen(source_str) as response:  # nosec B310
            lines = [line.decode("utf-8") for line in response]
    else:
        with open(source, "r", encoding="utf-8") as file:
            lines = file.readlines()

    sets: list[list[int] | list[str]] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if numeric_only:
            values = [int(x) for x in re.findall(r"\d+", line)]
            if values:
                sets.append(values)
            continue

        parts = line.split()
        try:
            sets.append([int(x) for x in parts])
        except ValueError:
            sets.append(parts)

    return sets


def find_files(input_path: str | Path, suffix: str) -> list[Path]:
    """Find files recursively when input_path is a folder; otherwise return the file."""
    input_path = Path(input_path)

    if input_path.is_dir():
        return sorted(input_path.rglob(f"*{suffix}"))

    return [input_path]


# ---------------------------------------------------------------------------
# Shared table plotting helpers
# ---------------------------------------------------------------------------


def save_table_image(
    df: pd.DataFrame,
    title: str,
    output_path: str | Path,
    *,
    figsize: tuple[float, float] | None = None,
    font_size: int = 8,
    scale: tuple[float, float] = (1.0, 1.4),
) -> Path:
    """Save a DataFrame as an image table."""
    display_df = df.copy()

    for column in display_df.columns:
        if pd.api.types.is_float_dtype(display_df[column]):
            display_df[column] = display_df[column].map(lambda x: f"{x:.4f}")

    if figsize is None:
        fig_height = max(2.5, 0.45 * len(display_df) + 1.5)
        fig_width = max(10, 1.5 * len(display_df.columns))
        figsize = (fig_width, fig_height)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(*scale)

    ax.set_title(title, fontsize=14, pad=20)
    return save_current_figure(output_path)


def save_table_pages(
    df: pd.DataFrame,
    title: str,
    prefix: str,
    output_folder: str | Path,
    *,
    rows_per_page: int = 12,
) -> list[Path]:
    """Split a DataFrame table into page images."""
    output_folder = ensure_dir(output_folder)
    page_paths: list[Path] = []

    if df.empty:
        return page_paths

    num_pages = math.ceil(len(df) / rows_per_page)
    for page_num in range(num_pages):
        part = df.iloc[page_num * rows_per_page : (page_num + 1) * rows_per_page]
        page_path = output_folder / f"{prefix}_page_{page_num + 1}.png"
        save_table_image(part, f"{title} — Page {page_num + 1}", page_path)
        page_paths.append(page_path)

    return page_paths


def save_combined_page_images(
    left_pages: list[Path],
    right_pages: list[Path],
    output_folder: str | Path,
    *,
    prefix: str = "dataset_stats_combined_page",
) -> list[Path]:
    """Combine matching left/right table page images into side-by-side images."""
    output_folder = ensure_dir(output_folder)
    combined_paths: list[Path] = []
    max_pages = max(len(left_pages), len(right_pages), 0)

    for index in range(max_pages):
        selected: list[Path] = []

        if index < len(left_pages):
            selected.append(left_pages[index])
        if index < len(right_pages):
            selected.append(right_pages[index])

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        axes_list = list(np.atleast_1d(axes))

        for ax, image_path in zip(axes_list, selected):
            ax.imshow(plt.imread(image_path))
            ax.axis("off")

        for ax in axes_list[len(selected) :]:
            ax.axis("off")

        combined_path = output_folder / f"{prefix}_{index + 1}.png"
        save_current_figure(combined_path)
        combined_paths.append(combined_path)

    return combined_paths


# ---------------------------------------------------------------------------
# MV vs Greedy coverage plots
# ---------------------------------------------------------------------------


def load_mv_greedy_csv(csv_path: str | Path, effective_k: int) -> pd.DataFrame:
    """Load MV/Greedy results and compute MV/Greedy coverage ratio."""
    print(f"Reading: {csv_path}")
    df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")

    required_columns = ["dataset", "run_id", "k", "MV_coverage", "greedy_coverage"]
    require_columns(df, required_columns, csv_path)

    df = df.copy()
    df["dataset"] = df["dataset"].astype(str).str.strip()
    df = df[df["k"] <= effective_k].copy()
    df["ratio_MV_to_greedy"] = safe_ratio(df["MV_coverage"], df["greedy_coverage"])
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["ratio_MV_to_greedy"])

    return df[
        ["dataset", "run_id", "k", "MV_coverage", "greedy_coverage", "ratio_MV_to_greedy"]
    ].copy()


def summarize_shuffle_counts(shuffled_result: pd.DataFrame) -> pd.DataFrame:
    """Attach number of unique shuffled runs per dataset."""
    shuffled_result = shuffled_result.copy()
    shuffled_result["MV_beats_greedy"] = (
        shuffled_result["MV_coverage"] >= shuffled_result["greedy_coverage"]
    ).astype(int)

    dataset_runs = (
        shuffled_result.groupby("dataset")["run_id"].nunique().reset_index(name="num_shuffles")
    )

    print("Detected shuffle counts:")
    print(dataset_runs.groupby("num_shuffles")["dataset"].apply(list).to_string())

    return shuffled_result.merge(dataset_runs, on="dataset", how="left")


def plot_ratio_summary(
    summary: pd.DataFrame,
    output_path: str | Path,
    *,
    y_column: str,
    lower_column: str,
    upper_column: str,
    title: str,
    ylabel: str = "Mean MV coverage / Greedy coverage",
    note: str,
    ratio_ylim: tuple[float, float] = (0.70, 1.05),
    range_label_suffix: str | None = None,
) -> None:
    """Plot ratio summary lines with shaded intervals."""
    fig, ax = plt.subplots(figsize=(12, 7))

    for dataset in sorted(summary["dataset"].unique()):
        dataset_summary = summary[summary["dataset"] == dataset].sort_values("k")
        x_values = dataset_summary["k"].to_numpy()
        y_values = dataset_summary[y_column].to_numpy()
        lower_values = dataset_summary[lower_column].to_numpy()
        upper_values = dataset_summary[upper_column].to_numpy()

        line_label = dataset if range_label_suffix is None else f"{dataset} mean"
        line, = ax.plot(
            x_values,
            y_values,
            linewidth=2,
            marker="o",
            markersize=3,
            label=line_label,
        )

        fill_label = None if range_label_suffix is None else f"{dataset} {range_label_suffix}"
        ax.fill_between(
            x_values,
            lower_values,
            upper_values,
            alpha=0.18,
            color=line.get_color(),
            label=fill_label,
        )

    ax.axhline(1.0, linestyle=":", linewidth=2, color="black", label="Equal coverage")
    ax.text(
        0.01,
        0.02,
        note,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.8, edgecolor="gray"),
    )
    ax.set_xlabel("k")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(ratio_ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    save_current_figure(output_path)


def handle_10_shuffle_case(
    shuffled_result: pd.DataFrame,
    output_folder: Path,
    effective_k: int,
    ratio_ylim: tuple[float, float],
) -> pd.DataFrame:
    """Save 10-shuffle CSV and line plot."""
    shuffled_10 = shuffled_result[shuffled_result["num_shuffles"] == 10].copy()

    if shuffled_10.empty:
        print("No datasets with exactly 10 shuffled runs found.")
        return pd.DataFrame()

    summary = (
        shuffled_10.groupby(["dataset", "k"])
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            min_ratio=("ratio_MV_to_greedy", "min"),
            max_ratio=("ratio_MV_to_greedy", "max"),
            median_ratio=("ratio_MV_to_greedy", "median"),
            n=("ratio_MV_to_greedy", "size"),
        )
        .reset_index()
    )

    csv_path = output_folder / f"10_shuffle_ratio_mean_min_max_by_k_1_to_{effective_k}.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    plot_ratio_summary(
        summary,
        output_folder / f"10_shuffle_ratio_mean_min_max_lineplot_1_to_{effective_k}.png",
        y_column="mean_ratio",
        lower_column="min_ratio",
        upper_column="max_ratio",
        title=f"10 shuffled runs: mean MV/Greedy ratio with min–max range, k ≤ {effective_k}",
        ylabel="MV coverage / Greedy coverage",
        note="Lines show mean MV/Greedy ratio; shaded bands show min–max range across 10 shuffles.",
        ratio_ylim=ratio_ylim,
        range_label_suffix="min–max range",
    )

    return summary


def handle_100_shuffle_case(
    shuffled_result: pd.DataFrame,
    output_folder: Path,
    effective_k: int,
    ratio_ylim: tuple[float, float],
) -> pd.DataFrame:
    """Save 100-shuffle CSV and line plot."""
    shuffled_100 = shuffled_result[shuffled_result["num_shuffles"] == 100].copy()

    if shuffled_100.empty:
        print("No datasets with exactly 100 shuffled runs found.")
        return pd.DataFrame()

    summary = (
        shuffled_100.groupby(["dataset", "k"])
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            std_ratio=("ratio_MV_to_greedy", "std"),
            n=("ratio_MV_to_greedy", "size"),
        )
        .reset_index()
    )

    delta_summary = (
        shuffled_100.assign(delta=lambda x: x["MV_coverage"] - x["greedy_coverage"])
        .groupby(["dataset", "k"])
        .agg(mean_delta=("delta", "mean"), std_delta=("delta", "std"))
        .reset_index()
    )

    summary = summary.merge(delta_summary, on=["dataset", "k"], how="left")
    summary["std_ratio"] = summary["std_ratio"].fillna(0.0)
    summary["ci95_ratio"] = 1.96 * summary["std_ratio"] / np.sqrt(summary["n"])
    summary["ci_lower"] = summary["mean_ratio"] - summary["ci95_ratio"]
    summary["ci_upper"] = summary["mean_ratio"] + summary["ci95_ratio"]

    csv_path = output_folder / f"100_shuffle_ratio_mean_ci_by_k_1_to_{effective_k}.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    plot_ratio_summary(
        summary,
        output_folder / f"100_shuffle_ratio_lineplot_mean_95ci_1_to_{effective_k}.png",
        y_column="mean_ratio",
        lower_column="ci_lower",
        upper_column="ci_upper",
        title=f"100 shuffled runs: mean MV/Greedy ratio with 95% CI, k ≤ {effective_k}",
        note="Lines show mean MV/Greedy ratio; shaded bands show 95% confidence intervals.",
        ratio_ylim=ratio_ylim,
    )

    return summary


def handle_1000_shuffle_case(
    shuffled_result: pd.DataFrame,
    output_folder: Path,
    effective_k: int,
    ratio_ylim: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save 1000-shuffle success-rate and ratio outputs."""
    shuffled_1000 = shuffled_result[shuffled_result["num_shuffles"] == 1000].copy()

    if shuffled_1000.empty:
        print("No datasets with exactly 1000 shuffled runs found.")
        return pd.DataFrame(), pd.DataFrame()

    bins = [0, 20, 40, 60, 80, 100]
    labels = ["1–20", "21–40", "41–60", "61–80", "81–100"]

    shuffled_1000["k_group"] = pd.cut(
        shuffled_1000["k"], bins=bins, labels=labels, include_lowest=True
    )

    success_summary = (
        shuffled_1000.groupby(["dataset", "k_group"], observed=False)
        .agg(
            success_percent=("MV_beats_greedy", lambda x: 100.0 * x.mean()),
            instances=("MV_beats_greedy", "size"),
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            std_ratio=("ratio_MV_to_greedy", "std"),
        )
        .reset_index()
    )

    success_csv = output_folder / f"1000_shuffle_success_by_k_group_1_to_{effective_k}.csv"
    success_summary.to_csv(success_csv, index=False)
    print(f"Saved: {success_csv}")

    pivot = success_summary.pivot(index="k_group", columns="dataset", values="success_percent")
    pivot = pivot.reindex(labels)

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="barh", ax=ax, width=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% cases where MV ≥ Greedy")
    ax.set_ylabel("k range")
    ax.set_title(f"1000 shuffled runs: MV ≥ Greedy success rate by k group, k ≤ {effective_k}")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, title="Dataset", loc="lower right")
    save_current_figure(output_folder / f"1000_shuffle_success_barh_k_groups_1_to_{effective_k}.png")

    ratio_summary = (
        shuffled_1000.groupby(["dataset", "k"])
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            median_ratio=("ratio_MV_to_greedy", "median"),
            p05_ratio=("ratio_MV_to_greedy", lambda x: np.percentile(x, 5)),
            p95_ratio=("ratio_MV_to_greedy", lambda x: np.percentile(x, 95)),
            n=("ratio_MV_to_greedy", "size"),
        )
        .reset_index()
    )

    ratio_csv = output_folder / f"1000_shuffle_ratio_by_k_5_95_interval_1_to_{effective_k}.csv"
    ratio_summary.to_csv(ratio_csv, index=False)
    print(f"Saved: {ratio_csv}")

    plot_ratio_summary(
        ratio_summary,
        output_folder / f"1000_shuffle_ratio_lineplot_mean_5_95_interval_1_to_{effective_k}.png",
        y_column="mean_ratio",
        lower_column="p05_ratio",
        upper_column="p95_ratio",
        title=(
            "1000 shuffled runs: mean MV/Greedy ratio with "
            f"5th–95th percentile interval, k ≤ {effective_k}"
        ),
        note="Lines show mean MV/Greedy ratio; shaded bands show 5th–95th percentile interval.",
        ratio_ylim=ratio_ylim,
    )

    return success_summary, ratio_summary


def handle_other_shuffle_counts(
    shuffled_result: pd.DataFrame,
    output_folder: Path,
    effective_k: int,
) -> pd.DataFrame:
    """Save summary for datasets with shuffle counts other than 10, 100, or 1000."""
    other_shuffled = shuffled_result[~shuffled_result["num_shuffles"].isin([10, 100, 1000])].copy()

    if other_shuffled.empty:
        return pd.DataFrame()

    summary = (
        other_shuffled.groupby(["num_shuffles", "dataset", "k"])
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            std_ratio=("ratio_MV_to_greedy", "std"),
            success_percent=("MV_beats_greedy", lambda x: 100.0 * x.mean()),
            instances=("MV_beats_greedy", "size"),
        )
        .reset_index()
    )

    csv_path = output_folder / f"other_shuffle_counts_summary_1_to_{effective_k}.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    return summary


def handle_no_shuffle_summary(
    no_shuffled_csv: str | Path,
    output_folder: Path,
    effective_k: int,
    ratio_ylim: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save no-shuffle ratio summary and dot plot."""
    no_shuffle_result = load_mv_greedy_csv(no_shuffled_csv, effective_k)

    summary = (
        no_shuffle_result.groupby("dataset")
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            min_ratio=("ratio_MV_to_greedy", "min"),
            max_ratio=("ratio_MV_to_greedy", "max"),
            std_ratio=("ratio_MV_to_greedy", "std"),
            num_k=("k", "nunique"),
        )
        .reset_index()
    )

    summary["std_ratio"] = summary["std_ratio"].fillna(0.0)
    summary = summary.sort_values("mean_ratio")

    csv_path = output_folder / "no_shuffle_ratio_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    fig, ax = plt.subplots(figsize=(10, 6))
    y_positions = np.arange(len(summary))

    ax.hlines(
        y=y_positions,
        xmin=summary["min_ratio"],
        xmax=summary["max_ratio"],
        linewidth=4,
        alpha=0.45,
        label="Min–max range",
    )
    ax.errorbar(
        summary["mean_ratio"],
        y_positions,
        xerr=summary["std_ratio"],
        fmt="o",
        markersize=7,
        capsize=4,
        linewidth=1.5,
        label="Mean ± std",
    )
    ax.axvline(1.0, linestyle=":", linewidth=1.5, label="Equal coverage")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(summary["dataset"])
    ax.set_xlim(ratio_ylim)
    ax.set_xlabel("MV coverage / Greedy coverage")
    ax.set_ylabel("Dataset")
    ax.set_title(f"No-shuffle MV/Greedy ratio summary across k ≤ {effective_k}")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()

    save_current_figure(output_folder / "no_shuffle_ratio_summary_dotplot.png")
    return no_shuffle_result, summary





# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------


def dataset_name_without_extension(path: Path) -> str:
    """Return a clean dataset name from a file path."""
    return path.stem


def compute_dataset_statistics(input_folder: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute set-size, element-frequency, and density statistics."""
    input_folder = Path(input_folder)
    size_rows: list[dict[str, float | int | str]] = []
    frequency_rows: list[dict[str, float | int | str]] = []

    for path in sorted(input_folder.iterdir()):
        if not path.is_file():
            continue

        sets = read_sets(path, numeric_only=True)
        if not sets:
            continue

        set_sizes = np.array([len(set_values) for set_values in sets], dtype=float)
        all_elements = [element for set_values in sets for element in set_values]
        element_counter = Counter(all_elements)
        element_frequencies = np.array(list(element_counter.values()), dtype=float)

        universe_size = len(element_counter)
        number_of_sets = len(sets)
        total_edges = int(set_sizes.sum())
        density = (
            total_edges / (universe_size * number_of_sets)
            if universe_size > 0 and number_of_sets > 0
            else 0.0
        )

        dataset_name = dataset_name_without_extension(path)
        size_rows.append(
            {
                "dataset": dataset_name,
                "|U|": universe_size,
                "|S|": number_of_sets,
                "set_size_mean": set_sizes.mean(),
                "set_size_std": set_sizes.std(ddof=1) if len(set_sizes) > 1 else 0.0,
                "set_size_min": int(set_sizes.min()),
                "set_size_max": int(set_sizes.max()),
            }
        )
        frequency_rows.append(
            {
                "dataset": dataset_name,
                "element_freq_mean": element_frequencies.mean(),
                "element_freq_std": (
                    element_frequencies.std(ddof=1) if len(element_frequencies) > 1 else 0.0
                ),
                "element_freq_min": int(element_frequencies.min()),
                "element_freq_max": int(element_frequencies.max()),
                "density": density,
            }
        )

    return pd.DataFrame(size_rows), pd.DataFrame(frequency_rows)





# ---------------------------------------------------------------------------
# LAA vs Greedy set-cover plots
# ---------------------------------------------------------------------------


def load_csvs(input_path: str | Path) -> pd.DataFrame:
    """Load one CSV or all CSVs below a folder."""
    csv_files = find_files(input_path, ".csv")
    if not csv_files:
        raise RuntimeError("No CSV files found.")

    frames = []
    for csv_file in csv_files:
        temp = pd.read_csv(csv_file)
        temp["source_csv"] = str(csv_file)
        frames.append(temp)

    return pd.concat(frames, ignore_index=True)





# ---------------------------------------------------------------------------
# High-degree set counts and generated-data streaming comparison
# ---------------------------------------------------------------------------


def read_set_sizes_and_n(file_path: str | Path) -> tuple[list[int], int]:
    """Read set sizes and infer n from maximum element id + 1."""
    set_sizes: list[int] = []
    max_element = -1

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            elements = line.strip().split()
            set_sizes.append(len(elements))
            for element in elements:
                max_element = max(max_element, int(element))

    return set_sizes, max_element + 1



def compute_high_degree_rows(
    df: pd.DataFrame,
    generated_data_folder: str | Path,
    epsilon: float,
) -> pd.DataFrame:
    """Compute high-degree set counts for generated txt files."""
    txt_files = sorted(Path(generated_data_folder).rglob("*.txt"))
    if not txt_files:
        raise RuntimeError("No generated txt files found.")

    rows = []
    for txt_file in txt_files:
        dataset_name = txt_file.stem
        set_sizes, inferred_n = read_set_sizes_and_n(txt_file)
        if not set_sizes:
            continue

        matched = df[df["dataset"].astype(str).str.startswith(dataset_name)]
        n = int(matched["n"].iloc[0]) if not matched.empty and "n" in matched.columns else inferred_n
        threshold = math.ceil((epsilon**-2) * math.sqrt(n))

        rows.append(
            {
                "base_dataset": dataset_name,
                "num_high_degree_sets": sum(size >= threshold for size in set_sizes),
                "threshold": threshold,
            }
        )

    return pd.DataFrame(rows)





