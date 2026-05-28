import ast
import glob
import math
import os
import re
import urllib.request
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

def read_sets(source):
    """
    Each line in file = one set.

    Returns:
        S = [S1, S2, ..., Sm]
    """
    S = []

    if source.startswith("http"):
        f = urllib.request.urlopen(source)
        lines = (line.decode("utf-8") for line in f)
    else:
        lines = open(source, "r")

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue

        try:
            Si = list(map(int, parts))
        except:
            Si = parts

        S.append(Si)

    return S


def MV_Greedy_Coverage_Plot_From_100(
    no_shuffled_csv="Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv",
    shuffled_csv="Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_shuffled.csv",
    output_folder="Experiments/MV_vs_Greedy/Coverage_Plots",
    max_k=100,
    k_threshold=100
):

    os.makedirs(output_folder, exist_ok=True)

    effective_k = min(max_k, k_threshold) if k_threshold is not None else max_k
    print("Using effective_k =", effective_k)

    def build_result_from_csv(csv_path):
        print("Reading:", csv_path)

        df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")

        df["dataset"] = df["dataset"].astype(str).str.strip()
        df = df[df["k"] <= effective_k].copy()

        df["ratio_MV_to_greedy"] = np.where(
            df["greedy_coverage"] != 0,
            df["MV_coverage"] / df["greedy_coverage"],
            np.nan
        )

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["ratio_MV_to_greedy"])

        return df[[
            "dataset",
            "run_id",
            "k",
            "MV_coverage",
            "greedy_coverage",
            "ratio_MV_to_greedy"
        ]].copy()

    # ============================================================
    # LOAD SHUFFLED DATA
    # ============================================================

    shuffled_result = build_result_from_csv(shuffled_csv)

    shuffled_result["MV_beats_greedy"] = (
        shuffled_result["MV_coverage"] >= shuffled_result["greedy_coverage"]
    ).astype(int)

    dataset_runs = (
        shuffled_result
        .groupby("dataset")["run_id"]
        .nunique()
        .reset_index(name="num_shuffles")
    )

    shuffled_result = shuffled_result.merge(
        dataset_runs,
        on="dataset",
        how="left"
    )

    print("Detected shuffle counts:")
    print(
        dataset_runs
        .groupby("num_shuffles")["dataset"]
        .apply(list)
        .to_string()
    )

    bins = [0, 20, 40, 60, 80, 100]
    labels = ["1–20", "21–40", "41–60", "61–80", "81–100"]

    # Fixed ratio axis range for all MV/Greedy ratio plots
    ratio_ylim = (0.70, 1.05)

    # ============================================================
    # CASE 10 SHUFFLES
    # ============================================================

    shuffled_10 = shuffled_result[
        shuffled_result["num_shuffles"] == 10
    ].copy()

    raw_10_summary = pd.DataFrame()

    if len(shuffled_10) > 0:

        raw_10_summary = (
            shuffled_10
            .groupby(["dataset", "k"])
            .agg(
                mean_ratio=("ratio_MV_to_greedy", "mean"),
                min_ratio=("ratio_MV_to_greedy", "min"),
                max_ratio=("ratio_MV_to_greedy", "max"),
                median_ratio=("ratio_MV_to_greedy", "median"),
                n=("ratio_MV_to_greedy", "size")
            )
            .reset_index()
        )

        raw_10_csv = os.path.join(
            output_folder,
            f"10_shuffle_ratio_mean_min_max_by_k_1_to_{effective_k}.csv"
        )

        raw_10_summary.to_csv(raw_10_csv, index=False)
        print("Saved:", raw_10_csv)

        fig, ax = plt.subplots(figsize=(12, 7))

        datasets = sorted(raw_10_summary["dataset"].unique())

        for dataset in datasets:
            d = (
                raw_10_summary[
                    raw_10_summary["dataset"] == dataset
                ]
                .sort_values("k")
            )

            x = d["k"].to_numpy()
            mean_y = d["mean_ratio"].to_numpy()
            min_y = d["min_ratio"].to_numpy()
            max_y = d["max_ratio"].to_numpy()

            line, = ax.plot(
                x,
                mean_y,
                linewidth=2,
                marker="o",
                markersize=3,
                label=f"{dataset} mean"
            )

            ax.fill_between(
                x,
                min_y,
                max_y,
                alpha=0.18,
                color=line.get_color(),
                label=f"{dataset} min–max range"
            )

        ax.axhline(
            1.0,
            linestyle=":",
            linewidth=2,
            color="black",
            label="Equal coverage"
        )

        ax.text(
            0.01,
            0.02,
            "Lines show mean MV/Greedy ratio; shaded bands show min–max range across 10 shuffles.",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="bottom",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.8,
                edgecolor="gray"
            )
        )

        ax.set_xlabel("k")
        ax.set_ylabel("MV coverage / Greedy coverage")

        ax.set_title(
            f"10 shuffled runs: mean MV/Greedy ratio with min–max range, k ≤ {effective_k}"
        )

        ax.set_ylim(ratio_ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        raw_10_plot = os.path.join(
            output_folder,
            f"10_shuffle_ratio_mean_min_max_lineplot_1_to_{effective_k}.png"
        )

        plt.tight_layout()
        plt.savefig(raw_10_plot, dpi=300)
        plt.close()

        print("Saved:", raw_10_plot)

    else:
        print("No datasets with exactly 10 shuffled runs found.")

    # ============================================================
    # CASE 100 SHUFFLES
    # ============================================================

    shuffled_100 = shuffled_result[
        shuffled_result["num_shuffles"] == 100
    ].copy()

    ratio_100_summary = pd.DataFrame()

    if len(shuffled_100) > 0:

        ratio_100_summary = (
            shuffled_100
            .groupby(["dataset", "k"])
            .agg(
                mean_ratio=("ratio_MV_to_greedy", "mean"),
                std_ratio=("ratio_MV_to_greedy", "std"),
                n=("ratio_MV_to_greedy", "size")
            )
            .reset_index()
        )

        delta_100_summary = (
            shuffled_100
            .assign(delta=lambda x: x["MV_coverage"] - x["greedy_coverage"])
            .groupby(["dataset", "k"])
            .agg(
                mean_delta=("delta", "mean"),
                std_delta=("delta", "std")
            )
            .reset_index()
        )

        ratio_100_summary = ratio_100_summary.merge(
            delta_100_summary,
            on=["dataset", "k"],
            how="left"
        )

        ratio_100_summary["std_ratio"] = (
            ratio_100_summary["std_ratio"].fillna(0.0)
        )

        ratio_100_summary["ci95_ratio"] = (
            1.96
            * ratio_100_summary["std_ratio"]
            / np.sqrt(ratio_100_summary["n"])
        )

        ratio_100_csv = os.path.join(
            output_folder,
            f"100_shuffle_ratio_mean_ci_by_k_1_to_{effective_k}.csv"
        )

        ratio_100_summary.to_csv(ratio_100_csv, index=False)
        print("Saved:", ratio_100_csv)

        fig, ax = plt.subplots(figsize=(12, 7))

        datasets = sorted(ratio_100_summary["dataset"].unique())

        for dataset in datasets:
            d = (
                ratio_100_summary[
                    ratio_100_summary["dataset"] == dataset
                ]
                .sort_values("k")
            )

            x = d["k"].to_numpy()
            y = d["mean_ratio"].to_numpy()
            ci = d["ci95_ratio"].to_numpy()

            line, = ax.plot(
                x,
                y,
                linewidth=2,
                marker="o",
                markersize=3,
                label=dataset
            )

            ax.fill_between(
                x,
                y - ci,
                y + ci,
                alpha=0.18,
                color=line.get_color()
            )

        ax.axhline(
            1.0,
            linestyle=":",
            linewidth=2,
            color="black",
            label="Equal coverage"
        )

        ax.text(
            0.01,
            0.02,
            "Lines show mean MV/Greedy ratio; shaded bands show 95% confidence intervals.",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="bottom",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.8,
                edgecolor="gray"
            )
        )

        ax.set_xlabel("k")
        ax.set_ylabel("Mean MV coverage / Greedy coverage")

        ax.set_title(
            f"100 shuffled runs: mean MV/Greedy ratio with 95% CI, k ≤ {effective_k}"
        )

        ax.set_ylim(ratio_ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        ratio_100_plot = os.path.join(
            output_folder,
            f"100_shuffle_ratio_lineplot_mean_95ci_1_to_{effective_k}.png"
        )

        plt.tight_layout()
        plt.savefig(ratio_100_plot, dpi=300)
        plt.close()

        print("Saved:", ratio_100_plot)

    else:
        print("No datasets with exactly 100 shuffled runs found.")

    # ============================================================
    # CASE 1000 SHUFFLES
    # Success rate by k group + ratio plot by exact k.
    # Ratio interval: 5th–95th percentile.
    # ============================================================

    shuffled_1000 = shuffled_result[
        shuffled_result["num_shuffles"] == 1000
    ].copy()

    success_1000_summary = pd.DataFrame()
    ratio_1000_group_summary = pd.DataFrame()

    if len(shuffled_1000) > 0:

        # --------------------------------------------------------
        # SUCCESS RATE PLOT
        # This one stays grouped by k range.
        # --------------------------------------------------------

        shuffled_1000["k_group"] = pd.cut(
            shuffled_1000["k"],
            bins=bins,
            labels=labels,
            include_lowest=True
        )

        success_1000_summary = (
            shuffled_1000
            .groupby(["dataset", "k_group"], observed=False)
            .agg(
                success_percent=(
                    "MV_beats_greedy",
                    lambda x: 100.0 * x.mean()
                ),
                instances=("MV_beats_greedy", "size"),
                mean_ratio=("ratio_MV_to_greedy", "mean"),
                std_ratio=("ratio_MV_to_greedy", "std")
            )
            .reset_index()
        )

        success_1000_csv = os.path.join(
            output_folder,
            f"1000_shuffle_success_by_k_group_1_to_{effective_k}.csv"
        )

        success_1000_summary.to_csv(success_1000_csv, index=False)
        print("Saved:", success_1000_csv)

        pivot = success_1000_summary.pivot(
            index="k_group",
            columns="dataset",
            values="success_percent"
        )

        pivot = pivot.reindex(labels)

        fig, ax = plt.subplots(figsize=(11, 6))

        pivot.plot(
            kind="barh",
            ax=ax,
            width=0.8
        )

        ax.set_xlim(0, 100)
        ax.set_xlabel("% cases where MV ≥ Greedy")
        ax.set_ylabel("k range")

        ax.set_title(
            f"1000 shuffled runs: MV ≥ Greedy success rate by k group, k ≤ {effective_k}"
        )

        ax.grid(True, axis="x", alpha=0.3)

        ax.legend(
            fontsize=8,
            title="Dataset",
            loc="lower right"
        )

        success_1000_plot = os.path.join(
            output_folder,
            f"1000_shuffle_success_barh_k_groups_1_to_{effective_k}.png"
        )

        plt.tight_layout()
        plt.savefig(success_1000_plot, dpi=300)
        plt.close()

        print("Saved:", success_1000_plot)

        # --------------------------------------------------------
        # RATIO PLOT
        # This uses exact k values, NOT k_group.
        # Shaded interval = 5th to 95th percentile.
        # --------------------------------------------------------

        ratio_1000_group_summary = (
            shuffled_1000
            .groupby(["dataset", "k"])
            .agg(
                mean_ratio=("ratio_MV_to_greedy", "mean"),
                median_ratio=("ratio_MV_to_greedy", "median"),
                p05_ratio=(
                    "ratio_MV_to_greedy",
                    lambda x: np.percentile(x, 5)
                ),
                p95_ratio=(
                    "ratio_MV_to_greedy",
                    lambda x: np.percentile(x, 95)
                ),
                n=("ratio_MV_to_greedy", "size")
            )
            .reset_index()
        )

        ratio_1000_csv = os.path.join(
            output_folder,
            f"1000_shuffle_ratio_by_k_5_95_interval_1_to_{effective_k}.csv"
        )

        ratio_1000_group_summary.to_csv(ratio_1000_csv, index=False)
        print("Saved:", ratio_1000_csv)

        fig, ax = plt.subplots(figsize=(12, 7))

        for dataset in sorted(ratio_1000_group_summary["dataset"].unique()):
            d = (
                ratio_1000_group_summary[
                    ratio_1000_group_summary["dataset"] == dataset
                ]
                .sort_values("k")
            )

            x = d["k"].to_numpy()
            y = d["mean_ratio"].to_numpy()
            p05 = d["p05_ratio"].to_numpy()
            p95 = d["p95_ratio"].to_numpy()

            line, = ax.plot(
                x,
                y,
                linewidth=2,
                marker="o",
                markersize=3,
                label=dataset
            )

            ax.fill_between(
                x,
                p05,
                p95,
                alpha=0.18,
                color=line.get_color()
            )

        ax.axhline(
            1.0,
            linestyle=":",
            linewidth=2,
            color="black",
            label="Equal coverage"
        )

        ax.text(
            0.01,
            0.02,
            "Lines show mean MV/Greedy ratio; shaded bands show 5th–95th percentile interval.",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="bottom",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.8,
                edgecolor="gray"
            )
        )

        ax.set_xlabel("k")
        ax.set_ylabel("Mean MV coverage / Greedy coverage")

        ax.set_title(
            f"1000 shuffled runs: mean MV/Greedy ratio with 5th–95th percentile interval, k ≤ {effective_k}"
        )

        ax.set_ylim(ratio_ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        ratio_1000_plot = os.path.join(
            output_folder,
            f"1000_shuffle_ratio_lineplot_mean_5_95_interval_1_to_{effective_k}.png"
        )

        plt.tight_layout()
        plt.savefig(ratio_1000_plot, dpi=300)
        plt.close()

        print("Saved:", ratio_1000_plot)

    else:
        print("No datasets with exactly 1000 shuffled runs found.")

    # ============================================================
    # OTHER SHUFFLE COUNTS
    # Save summary only.
    # ============================================================

    other_shuffled = shuffled_result[
        ~shuffled_result["num_shuffles"].isin([10, 100, 1000])
    ].copy()

    other_shuffle_summary = pd.DataFrame()

    if len(other_shuffled) > 0:
        other_shuffle_summary = (
            other_shuffled
            .groupby(["num_shuffles", "dataset", "k"])
            .agg(
                mean_ratio=("ratio_MV_to_greedy", "mean"),
                std_ratio=("ratio_MV_to_greedy", "std"),
                success_percent=(
                    "MV_beats_greedy",
                    lambda x: 100.0 * x.mean()
                ),
                instances=("MV_beats_greedy", "size")
            )
            .reset_index()
        )

        other_csv = os.path.join(
            output_folder,
            f"other_shuffle_counts_summary_1_to_{effective_k}.csv"
        )

        other_shuffle_summary.to_csv(other_csv, index=False)
        print("Saved:", other_csv)

    # ============================================================
    # NO-SHUFFLE SUMMARY DOT PLOT
    # Keeps the no-shuffle plot, but uses the same fixed ratio axis.
    # Since the ratio is on the x-axis here, we use set_xlim.
    # ============================================================

    no_shuffle_result = build_result_from_csv(no_shuffled_csv)

    no_shuffle_summary = (
        no_shuffle_result
        .groupby("dataset")
        .agg(
            mean_ratio=("ratio_MV_to_greedy", "mean"),
            min_ratio=("ratio_MV_to_greedy", "min"),
            max_ratio=("ratio_MV_to_greedy", "max"),
            std_ratio=("ratio_MV_to_greedy", "std"),
            num_k=("k", "nunique")
        )
        .reset_index()
    )

    no_shuffle_summary["std_ratio"] = (
        no_shuffle_summary["std_ratio"].fillna(0.0)
    )

    no_shuffle_summary = no_shuffle_summary.sort_values("mean_ratio")

    summary_csv_path = os.path.join(
        output_folder,
        "no_shuffle_ratio_summary.csv"
    )

    no_shuffle_summary.to_csv(summary_csv_path, index=False)
    print("Saved:", summary_csv_path)

    fig, ax = plt.subplots(figsize=(10, 6))

    y_positions = np.arange(len(no_shuffle_summary))

    ax.hlines(
        y=y_positions,
        xmin=no_shuffle_summary["min_ratio"],
        xmax=no_shuffle_summary["max_ratio"],
        linewidth=4,
        alpha=0.45,
        label="Min–max range"
    )

    ax.errorbar(
        no_shuffle_summary["mean_ratio"],
        y_positions,
        xerr=no_shuffle_summary["std_ratio"],
        fmt="o",
        markersize=7,
        capsize=4,
        linewidth=1.5,
        label="Mean ± std"
    )

    ax.axvline(
        1.0,
        linestyle=":",
        linewidth=1.5,
        label="Equal coverage"
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(no_shuffle_summary["dataset"])

    ax.set_xlim(ratio_ylim)

    ax.set_xlabel("MV coverage / Greedy coverage")
    ax.set_ylabel("Dataset")

    ax.set_title(
        f"No-shuffle MV/Greedy ratio summary across k ≤ {effective_k}"
    )

    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()

    plot_path = os.path.join(
        output_folder,
        "no_shuffle_ratio_summary_dotplot.png"
    )

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("Saved:", plot_path)
    print("Done.")

    return {
        "shuffled": shuffled_result,
        "raw_10_summary": raw_10_summary,
        "ratio_100_summary": ratio_100_summary,
        "success_1000_summary": success_1000_summary,
        "ratio_1000_group_summary": ratio_1000_group_summary,
        "other_shuffle_summary": other_shuffle_summary,
        "no_shuffle": no_shuffle_result,
        "no_shuffle_summary": no_shuffle_summary
    }


def Dataset_Stats_Plotting(
    input_folder,
    output_folder="Experiments/Dataset_Stats"
):
    os.makedirs(output_folder, exist_ok=True)

    # =========================
    # READ SETS — Python version of your C++ reader
    # =========================

    def read_sets(filename):
        S = []

        with open(filename, "r") as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                nums = re.findall(r"\d+", line)
                Si = [int(x) for x in nums]

                if Si:
                    S.append(Si)

        return S

    # =========================
    # COMPUTE DATASET STATS
    # =========================

    size_rows = []
    frequency_rows = []

    for filename in sorted(os.listdir(input_folder)):
        # if not filename.endswith(".dat"):
        #     continue

        path = os.path.join(input_folder, filename)
        dataset_name = filename[:-4]  # remove ".dat"

        S = read_sets(path)

        if len(S) == 0:
            continue

        set_sizes = np.array([len(s) for s in S], dtype=float)

        all_elements = []
        for s in S:
            all_elements.extend(s)

        element_counter = Counter(all_elements)
        element_frequencies = np.array(list(element_counter.values()), dtype=float)

        universe_size = len(element_counter)
        number_of_sets = len(S)
        total_edges = int(set_sizes.sum())

        density = (
            total_edges / (universe_size * number_of_sets)
            if universe_size > 0 and number_of_sets > 0
            else 0
        )

        size_rows.append({
            "dataset": dataset_name,
            "|U|": universe_size,
            "|S|": number_of_sets,
            "set_size_mean": set_sizes.mean(),
            "set_size_std": set_sizes.std(ddof=1) if len(set_sizes) > 1 else 0.0,
            "set_size_min": int(set_sizes.min()),
            "set_size_max": int(set_sizes.max()),
        })

        frequency_rows.append({
            "dataset": dataset_name,
            "element_freq_mean": element_frequencies.mean(),
            "element_freq_std": element_frequencies.std(ddof=1)
            if len(element_frequencies) > 1 else 0.0,
            "element_freq_min": int(element_frequencies.min()),
            "element_freq_max": int(element_frequencies.max()),
            "density": density,
        })

    size_df = pd.DataFrame(size_rows)
    freq_df = pd.DataFrame(frequency_rows)

    size_csv = os.path.join(output_folder, "dataset_size_stats.csv")
    freq_csv = os.path.join(output_folder, "dataset_frequency_density_stats.csv")

    size_df.to_csv(size_csv, index=False)
    freq_df.to_csv(freq_csv, index=False)

    # =========================
    # SAVE TABLE AS IMAGE
    # =========================

    def save_table_image(df, title, output_path):
        fig_height = max(2.5, 0.45 * len(df) + 1.5)
        fig_width = max(10, 1.5 * len(df.columns))

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.axis("off")

        display_df = df.copy()

        for col in display_df.columns:
            if display_df[col].dtype == "float64":
                display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

        table = ax.table(
            cellText=display_df.values,
            colLabels=display_df.columns,
            loc="center",
            cellLoc="center",
            colLoc="center",
        )

        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.4)

        ax.set_title(title, fontsize=14, pad=20)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

    size_table_img = os.path.join(output_folder, "dataset_size_stats_table.png")
    freq_table_img = os.path.join(output_folder, "dataset_frequency_density_stats_table.png")

    save_table_image(
        size_df,
        "Dataset Size and Set Size Statistics",
        size_table_img
    )

    save_table_image(
        freq_df,
        "Element Frequency and Density Statistics",
        freq_table_img
    )

    # =========================
    # SPLIT TABLES INTO PAGE IMAGES
    # =========================

    page_folder = os.path.join(output_folder, "pages")
    os.makedirs(page_folder, exist_ok=True)

    def save_table_pages(df, title, prefix, rows_per_page=12):
        page_paths = []

        num_pages = math.ceil(len(df) / rows_per_page)

        for page_num in range(num_pages):
            part = df.iloc[
                page_num * rows_per_page:(page_num + 1) * rows_per_page
            ]

            page_path = os.path.join(
                page_folder,
                f"{prefix}_page_{page_num + 1}.png"
            )

            save_table_image(
                part,
                f"{title} — Page {page_num + 1}",
                page_path
            )

            page_paths.append(page_path)

        return page_paths

    size_pages = save_table_pages(
        size_df,
        "Dataset Size and Set Size Statistics",
        "dataset_size_stats"
    )

    freq_pages = save_table_pages(
        freq_df,
        "Element Frequency and Density Statistics",
        "dataset_frequency_density_stats"
    )

    # =========================
    # COMBINED PAGE IMAGE
    # =========================

    combined_folder = os.path.join(output_folder, "combined_pages")
    os.makedirs(combined_folder, exist_ok=True)

    combined_paths = []

    max_pages = max(len(size_pages), len(freq_pages))

    for i in range(max_pages):
        selected = []

        if i < len(size_pages):
            selected.append(size_pages[i])

        if i < len(freq_pages):
            selected.append(freq_pages[i])

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        if len(selected) == 1:
            axes = [axes[0], axes[1]]

        for ax, img_path in zip(axes, selected):
            img = plt.imread(img_path)
            ax.imshow(img)
            ax.axis("off")

        for ax in axes[len(selected):]:
            ax.axis("off")

        combined_path = os.path.join(
            combined_folder,
            f"dataset_stats_combined_page_{i + 1}.png"
        )

        plt.tight_layout()
        plt.savefig(combined_path, dpi=300)
        plt.close()

        combined_paths.append(combined_path)

    print("Done.")
    print("Size stats CSV:", size_csv)
    print("Frequency/density stats CSV:", freq_csv)
    print("Size table image:", size_table_img)
    print("Frequency/density table image:", freq_table_img)
    print("Split pages:", page_folder)
    print("Combined pages:", combined_folder)

    return size_df, freq_df


Dataset_Stats_Plotting("Data","")
def Plot_LAA_vs_Greedy_Set_Cover(
    input_path,
    output_folder
):

    os.makedirs(output_folder, exist_ok=True)

    # ============================================================
    # LOAD ALL CSV FILES
    # ============================================================

    if os.path.isdir(input_path):
        csv_files = glob.glob(
            os.path.join(input_path, "**", "*.csv"),
            recursive=True
        )
    else:
        csv_files = [input_path]

    if not csv_files:
        raise RuntimeError("No CSV files found.")

    dfs = []

    for csv_file in csv_files:
        temp = pd.read_csv(csv_file)
        temp["source_csv"] = csv_file
        dfs.append(temp)

    df = pd.concat(
        dfs,
        ignore_index=True
    )

    # ============================================================
    # KEEP ONLY VALID ROWS
    # ============================================================

    df = df[
        (df["laa_valid"].astype(str).str.upper() == "YES") &
        (df["greedy_valid"].astype(str).str.upper() == "YES")
    ].copy()

    if df.empty:
        raise RuntimeError("No valid LAA and Greedy rows found.")

    # ============================================================
    # DEFINE RATE
    # ============================================================

    df["laa_solution"] = df["laa_picked"]
    df["greedy_solution"] = df["greedy_picked"]

    df["greedy_over_laa_rate"] = (
        df["greedy_solution"] /
        df["laa_solution"]
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    df = df.dropna(
        subset=["greedy_over_laa_rate"]
    )

    # ============================================================
    # GLOBAL STATS
    # ============================================================

    stats = {
        "mean": df["greedy_over_laa_rate"].mean(),
        "std": df["greedy_over_laa_rate"].std(),
        "min": df["greedy_over_laa_rate"].min(),
        "max": df["greedy_over_laa_rate"].max(),
        "median": df["greedy_over_laa_rate"].median(),
        "runs": len(df),

        "mean_laa_solution":
            df["laa_solution"].mean(),

        "mean_greedy_solution":
            df["greedy_solution"].mean(),

        "min_laa_solution":
            df["laa_solution"].min(),

        "min_greedy_solution":
            df["greedy_solution"].min(),

        "max_laa_solution":
            df["laa_solution"].max(),

        "max_greedy_solution":
            df["greedy_solution"].max(),
    }

    stats_df = pd.DataFrame([stats])

    stats_csv = os.path.join(
        output_folder,
        "LAA_vs_Greedy_SetCover_stats.csv"
    )

    stats_df.to_csv(
        stats_csv,
        index=False
    )

    processed_csv = os.path.join(
        output_folder,
        "LAA_vs_Greedy_SetCover_processed.csv"
    )

    df.to_csv(
        processed_csv,
        index=False
    )

    # ============================================================
    # BOXPLOT
    # ============================================================

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.boxplot(
        df["greedy_over_laa_rate"].to_numpy(),
        vert=False,
        showmeans=True
    )

    ax.axvline(
        1.0,
        linestyle="--",
        linewidth=2,
        label="Equal performance"
    )

    text = (
        f"mean = {stats['mean']:.4f}\n"
        f"std = {stats['std']:.4f}\n"
        f"min = {stats['min']:.4f}\n"
        f"max = {stats['max']:.4f}\n"
        f"median = {stats['median']:.4f}\n"
        f"runs = {stats['runs']}"
    )

    ax.text(
        0.98,
        0.95,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(
            boxstyle="round",
            alpha=0.15
        )
    )

    ax.set_yticks([1])

    ax.set_yticklabels([
        "Generated_Data"
    ])

    ax.set_xlabel(
        "Greedy solution / LAA solution"
    )

    ax.set_title(
        "Set Cover: LAA vs Greedy"
    )

    ax.grid(
        True,
        axis="x",
        alpha=0.3
    )

    ax.legend(fontsize=8)

    plt.tight_layout()

    plot_path = os.path.join(
        output_folder,
        "LAA_vs_Greedy_SetCover_boxplot.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    # ============================================================
    # SUMMARY TABLE
    # ============================================================

    table_df = df[
        (df["laa_valid"].astype(str).str.upper() == "YES") &
        (df["robust_valid"].astype(str).str.upper() == "YES")
    ].copy()

    # keep original dataset name
    table_df = table_df.sort_values(
        by=["dataset"],
        ascending=[True]
    )

    comparison_df = pd.DataFrame({

        "Dataset":
            table_df["dataset"],

        "Without Prediction (SSY)":
            table_df["robust_picked"],

        "With Prediction (D1)":
            table_df["laa_picked"],

        "With Prediction / Without Prediction":
            (
                table_df["laa_picked"] /
                table_df["robust_picked"]
            ).round(4),
    })

    comparison_csv = os.path.join(
        output_folder,
        "comparison_table.csv"
    )

    comparison_df.to_csv(
        comparison_csv,
        index=False
    )

    # ============================================================
    # DRAW TABLE
    # ============================================================

    fig_height = max(
        2,
        0.45 * len(comparison_df)
    )

    fig, ax = plt.subplots(
        figsize=(14, fig_height)
    )

    ax.axis("off")

    table = ax.table(
        cellText=comparison_df.values,
        colLabels=comparison_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)

    plt.title(
        "Comparison of D1 (with prediction) and SSY (without prediction) with ε = 0.2",
        fontsize=13,
        pad=20
    )

    table_path = os.path.join(
        output_folder,
        "comparison_table.png"
    )

    plt.savefig(
        table_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Done.")
    print("Stats CSV:", stats_csv)
    print("Processed CSV:", processed_csv)
    print("Boxplot:", plot_path)
    print("Comparison table CSV:", comparison_csv)
    print("Comparison table image:", table_path)

    return stats_df

def plot_num_sets_above_threshold(
    input_folder,
    output_folder,
    epsilon
):
    os.makedirs(output_folder, exist_ok=True)

    txt_files = glob.glob(
        os.path.join(input_folder, "**", "*.txt"),
        recursive=True
    )

    if not txt_files:
        raise RuntimeError("No txt files found.")

    rows = []

    for file_path in txt_files:
        set_sizes = []

        with open(file_path, "r") as f:
            for line in f:
                elements = line.strip().split()

                if elements:
                    set_sizes.append(len(elements))
                else:
                    set_sizes.append(0)

        if not set_sizes:
            continue

        # infer n from maximum element id + 1
        max_element = -1
        with open(file_path, "r") as f:
            for line in f:
                for x in line.strip().split():
                    max_element = max(max_element, int(x))

        n = max_element + 1
        m = len(set_sizes)

        threshold =  math.sqrt(n)/(epsilon * epsilon)

        count_above = sum(
            size >= threshold
            for size in set_sizes
        )

        rows.append({
            "dataset": os.path.basename(file_path),
            "n": n,
            "m": m,
            "threshold": threshold,
            "num_sets_above_threshold": count_above
        })

    df = pd.DataFrame(rows)

    csv_path = os.path.join(
        output_folder,
        "num_sets_above_threshold.csv"
    )

    df.to_csv(csv_path, index=False)

    # ============================================================
    # FREQUENCY BAR CHART
    # ============================================================

    freq = (
        df["num_sets_above_threshold"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        freq.index.astype(str),
        freq.values,
        edgecolor="black"
    )

    plt.xlabel(
        "Number of sets with degree at least ε√n"
    )

    plt.ylabel(
        "Number of instances"
    )

    plt.title(
        f"Frequency of Large Sets per Instance (ε = {epsilon})"
    )

    plt.grid(
        True,
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plot_path = os.path.join(
        output_folder,
        "frequency_large_sets.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved frequency plot:", plot_path)

    return df

def Plot_Streaming_Set_Cover_LAA_Generated_data(
    summary_csv,
    generated_data_folder,
    output_folder,
    epsilon=0.2
):
    

    os.makedirs(output_folder, exist_ok=True)

    # ============================================================
    # LOAD SUMMARY CSV
    # ============================================================

    df = pd.read_csv(summary_csv)

    df = df[
        (df["robust_valid"].astype(str).str.upper() == "YES") &
        (df["laa_valid"].astype(str).str.upper() == "YES")
    ].copy()

    if df.empty:
        raise RuntimeError("No valid rows found.")

    # ============================================================
    # COMPUTE HIGH-DEGREE SETS FROM TXT FILES
    # threshold = epsilon^{-2} * sqrt(n)
    # ============================================================

    txt_files = glob.glob(
        os.path.join(generated_data_folder, "**", "*.txt"),
        recursive=True
    )

    if not txt_files:
        raise RuntimeError("No generated txt files found.")

    high_degree_rows = []

    for txt_file in txt_files:
        dataset_name = os.path.splitext(os.path.basename(txt_file))[0]

        set_sizes = []

        with open(txt_file, "r") as f:
            for line in f:
                elements = line.strip().split()
                set_sizes.append(len(elements))

        if not set_sizes:
            continue

        matched = df[
            df["dataset"].astype(str).str.startswith(dataset_name)
        ]

        if not matched.empty:
            n = int(matched["n"].iloc[0])
        else:
            max_element = -1

            with open(txt_file, "r") as f:
                for line in f:
                    for x in line.strip().split():
                        max_element = max(max_element, int(x))

            n = max_element + 1

        threshold = math.ceil((epsilon ** -2) * math.sqrt(n))

        num_high_degree_sets = sum(
            size >= threshold
            for size in set_sizes
        )

        high_degree_rows.append({
            "base_dataset": dataset_name,
            "num_high_degree_sets": num_high_degree_sets,
            "threshold": threshold
        })

    high_df = pd.DataFrame(high_degree_rows)

    # ============================================================
    # MATCH DATASET NAMES
    # handles dataset_shuffle_0, dataset_shuffle_1, ...
    # ============================================================

    df["base_dataset"] = df["dataset"].astype(str).str.replace(
        r"_shuffle_\d+$",
        "",
        regex=True
    )

    df = df.merge(
        high_df,
        on="base_dataset",
        how="inner"
    )

    if df.empty:
        raise RuntimeError(
            "No matching dataset names between summary CSV and txt files."
        )

    # ============================================================
    # WITH / WITHOUT PREDICTION
    # without prediction = robust
    # with prediction = LAA
    # ============================================================

    df["without_prediction"] = df["robust_picked"]
    df["with_prediction"] = df["laa_picked"]

    df["with_over_without"] = (
        df["with_prediction"] /
        df["without_prediction"]
    )

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    df = df.dropna(
        subset=["with_over_without"]
    )

    # ============================================================
    # GROUPED TABLE: WITH PREDICTION / WITHOUT PREDICTION
    # ============================================================

    grouped = (
        df.groupby("num_high_degree_sets")
        .agg(
            number_of_instances=("with_over_without", "count"),
            min_with_without=("with_over_without", "min"),
            max_with_without=("with_over_without", "max"),
            mean_with_without=("with_over_without", "mean"),
        )
        .reset_index()
    )

    grouped = grouped.rename(columns={
        "num_high_degree_sets":
            "Number of high-degree sets",

        "number_of_instances":
            "Number of instances",

        "min_with_without":
            "Min With Prediction / Without Prediction",

        "max_with_without":
            "Max With Prediction / Without Prediction",

        "mean_with_without":
            "Mean With Prediction / Without Prediction",
    })

    grouped_csv = os.path.join(
        output_folder,
        "grouped_high_degree_comparison_table.csv"
    )

    grouped.to_csv(
        grouped_csv,
        index=False
    )

    display_df = grouped.copy()

    display_df["Number of high-degree sets"] = (
        display_df["Number of high-degree sets"].astype(int)
    )

    display_df["Number of instances"] = (
        display_df["Number of instances"].astype(int)
    )

    for col in [
        "Min With Prediction / Without Prediction",
        "Max With Prediction / Without Prediction",
        "Mean With Prediction / Without Prediction"
    ]:
        display_df[col] = display_df[col].round(4)

    fig_height = max(
        3,
        0.45 * len(display_df) + 1.5
    )

    fig, ax = plt.subplots(
        figsize=(15, fig_height)
    )

    ax.axis("off")

    ax.set_title(
        "Comparison of D1 (with prediction) and SSY (without prediction)\n"
        f"Grouped by Number of High-Degree Sets, ε = {epsilon}",
        fontsize=13,
        pad=20
    )

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.1, 1.4)

    grouped_table_path = os.path.join(
        output_folder,
        "grouped_high_degree_comparison_table.png"
    )

    plt.savefig(
        grouped_table_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ============================================================
    # TABLE: LAA / GREEDY
    # ============================================================

    greedy_df = df[
        (df["greedy_valid"].astype(str).str.upper() == "YES") &
        (df["laa_valid"].astype(str).str.upper() == "YES")
    ].copy()

    greedy_df["laa_over_greedy"] = (
        greedy_df["laa_picked"] /
        greedy_df["greedy_picked"]
    )

    greedy_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    greedy_df = greedy_df.dropna(
        subset=["laa_over_greedy"]
    )

    laa_greedy_table = pd.DataFrame({
        "Metric": [
            "Mean",
            "Std",
            "Min",
            "Max",
            "Median",
            "Number of instances"
        ],
        "LAA / Greedy": [
            greedy_df["laa_over_greedy"].mean(),
            greedy_df["laa_over_greedy"].std(),
            greedy_df["laa_over_greedy"].min(),
            greedy_df["laa_over_greedy"].max(),
            greedy_df["laa_over_greedy"].median(),
            len(greedy_df)
        ]
    })

    laa_greedy_csv = os.path.join(
        output_folder,
        "laa_over_greedy_table.csv"
    )

    laa_greedy_table.to_csv(
        laa_greedy_csv,
        index=False
    )

    display_laa_greedy = laa_greedy_table.copy()

    display_laa_greedy["LAA / Greedy"] = (
        display_laa_greedy["LAA / Greedy"]
        .apply(
            lambda x:
            f"{x:.4f}"
            if isinstance(x, float)
            else x
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 3)
    )

    ax.axis("off")

    ax.set_title(
        "Comparison Between LAA and Greedy Across Generated Instances",
        fontsize=13,
        pad=20
    )

    table = ax.table(
        cellText=display_laa_greedy.values,
        colLabels=display_laa_greedy.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    laa_greedy_table_path = os.path.join(
        output_folder,
        "laa_over_greedy_table.png"
    )

    plt.savefig(
        laa_greedy_table_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ============================================================
    # SORTED GREEDY / LAA PLOT
    # ============================================================

    greedy_df["greedy_over_laa_rate"] = (
        greedy_df["greedy_picked"] /
        greedy_df["laa_picked"]
    )

    greedy_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    greedy_df = greedy_df.dropna(
        subset=["greedy_over_laa_rate"]
    )

    sorted_rates = np.sort(
        greedy_df["greedy_over_laa_rate"].to_numpy()
    )

    mean_rate = sorted_rates.mean()
    std_rate = sorted_rates.std()
    min_rate = sorted_rates.min()
    max_rate = sorted_rates.max()
    median_rate = np.median(sorted_rates)

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.plot(
        range(len(sorted_rates)),
        sorted_rates,
        marker="o",
        markersize=4,
        linewidth=1.5
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=2,
        label="Equal performance"
    )

    ax.set_ylim(
        min_rate - 0.01,
        max_rate + 0.01
    )

    ax.set_xlabel(
        "Instances (sorted)"
    )

    ax.set_ylabel(
        "Greedy solution / LAA solution"
    )

    ax.set_title(
        "Greedy and LAA Produce Similar Solutions Across All Instances"
    )

    text = (
        f"mean = {mean_rate:.4f}\n"
        f"std = {std_rate:.4f}\n"
        f"min = {min_rate:.4f}\n"
        f"max = {max_rate:.4f}\n"
        f"median = {median_rate:.4f}\n"
        f"runs = {len(sorted_rates)}"
    )

    ax.text(
        0.98,
        0.05,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        bbox=dict(
            boxstyle="round",
            alpha=0.15
        )
    )

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    greedy_laa_plot_path = os.path.join(
        output_folder,
        "greedy_vs_laa_sorted_plot.png"
    )

    plt.savefig(
        greedy_laa_plot_path,
        dpi=300
    )

    plt.close()

    # ============================================================
    # PRINT
    # ============================================================

    print("Done.")
    print("Grouped high-degree table CSV:", grouped_csv)
    print("Grouped high-degree table image:", grouped_table_path)
    print("LAA/Greedy table CSV:", laa_greedy_csv)
    print("LAA/Greedy table image:", laa_greedy_table_path)
    print("Greedy/LAA sorted plot:", greedy_laa_plot_path)

    return grouped

def create_laa_source_tables_by_prediction_Coverage(
    csv_path,
    output_folder,
    figsize=(8, 5),
):
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(csv_path)

    df = df[
        ['dataset', 'k', 'LAA_source', 'LAA_epsilon', 'oracle_epsilon']
    ].copy()

    source_map = {
        'robust': 'R',
        'pythia': 'C',
        'consistency': 'C',
    }

    df['source_value'] = (
        df['LAA_source'].astype(str).str.lower().map(source_map)
    )

    csv_output = os.path.join(output_folder, 'laa_source_table.csv')

    full_table = df.pivot_table(
        index='dataset',
        columns=['oracle_epsilon', 'LAA_epsilon'],
        values='source_value',
        aggfunc='first'
    ).sort_index(axis=1)

    full_table.to_csv(csv_output)

    for oracle_eps in sorted(df['oracle_epsilon'].unique()):

        sub = df[df['oracle_epsilon'] == oracle_eps].copy()

        table = sub.pivot_table(
            index='dataset',
            columns='LAA_epsilon',
            values='source_value',
            aggfunc='first'
        )

        table = table.reindex(sorted(table.columns), axis=1)

        datasets = list(table.index)
        laa_eps_values = list(table.columns)

        dataset_w = 2.4
        cell_w = 0.75
        row_h = 0.42
        header_h = 0.55

        total_w = dataset_w + len(laa_eps_values) * cell_w
        total_h = header_h + len(datasets) * row_h

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(0, total_w)
        ax.set_ylim(-0.8, total_h + 1.1)
        ax.axis('off')

        ax.text(
            total_w / 2,
            total_h + 0.75,
            rf'LAA Source Attribution, Prediction Correctness = {0.5 + oracle_eps:.2f}',
            ha='center',
            va='center',
            fontsize=13,
            fontweight='bold'
        )

        ax.text(
            total_w / 2,
            total_h + 0.35,
            r'Columns: required LAA correctness probability $1/2 + \epsilon_{LAA}$',
            ha='center',
            va='center',
            fontsize=10
        )

        # Header
        ax.add_patch(Rectangle(
            (0, total_h - header_h),
            dataset_w,
            header_h,
            facecolor='#dce6f2',
            edgecolor='black'
        ))

        ax.text(
            dataset_w / 2,
            total_h - header_h / 2,
            'Dataset',
            ha='center',
            va='center',
            fontsize=9,
            fontweight='bold'
        )

        for j, laa_eps in enumerate(laa_eps_values):
            x0 = dataset_w + j * cell_w

            ax.add_patch(Rectangle(
                (x0, total_h - header_h),
                cell_w,
                header_h,
                facecolor='#dce6f2',
                edgecolor='black'
            ))

            ax.text(
                x0 + cell_w / 2,
                total_h - header_h / 2,
                f'{0.5 + laa_eps:.2f}',
                ha='center',
                va='center',
                fontsize=9,
                fontweight='bold'
            )

        # Data rows
        for i, dataset in enumerate(datasets):
            y0 = total_h - header_h - (i + 1) * row_h

            ax.add_patch(Rectangle(
                (0, y0),
                dataset_w,
                row_h,
                facecolor='#f2f2f2',
                edgecolor='black'
            ))

            ax.text(
                dataset_w / 2,
                y0 + row_h / 2,
                dataset,
                ha='center',
                va='center',
                fontsize=8,
                fontweight='bold'
            )

            for j, laa_eps in enumerate(laa_eps_values):
                value = table.loc[dataset, laa_eps]
                x0 = dataset_w + j * cell_w

                if value == 'R':
                    facecolor = '#d9ead3'
                    text_color = 'darkgreen'
                elif value == 'C':
                    facecolor = '#f4cccc'
                    text_color = 'darkred'
                else:
                    facecolor = 'white'
                    text_color = 'black'
                    value = ''

                ax.add_patch(Rectangle(
                    (x0, y0),
                    cell_w,
                    row_h,
                    facecolor=facecolor,
                    edgecolor='black'
                ))

                ax.text(
                    x0 + cell_w / 2,
                    y0 + row_h / 2,
                    value,
                    ha='center',
                    va='center',
                    fontsize=10,
                    fontweight='bold',
                    color=text_color
                )

        ax.text(
            total_w / 2,
            -0.45,
            'R = Robustness    |    C = Consistency',
            ha='center',
            va='center',
            fontsize=10
        )

        image_output = os.path.join(
            output_folder,
            f'laa_source_table_prediction_{oracle_eps:.2f}.png'
        )

        plt.savefig(image_output, dpi=300, bbox_inches='tight')
        plt.close()

        print(f'Saved image table to: {image_output}')

    print(f'Saved full CSV table to: {csv_output}')

    return full_table




def create_laa_source_rate_table(
    csv_path,
    output_folder,
    figsize=(10, 4.8),
):
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(csv_path)

    df = df[
        [
            'dataset',
            'LAA_source',
            'LAA_epsilon',
            'oracle_epsilon',
        ]
    ].copy()

    dataset_name = df['dataset'].iloc[0]

    df['prediction_correctness'] = 0.5 + df['oracle_epsilon']
    df['required_algorithm_correctness'] = 0.5 + df['LAA_epsilon']

    df['source_clean'] = df['LAA_source'].astype(str).str.lower()

    df['is_robust'] = df['source_clean'].eq('robust')
    df['is_consistency'] = df['source_clean'].isin(
        ['pythia', 'consistency']
    )

    grouped = df.groupby(
        ['prediction_correctness', 'required_algorithm_correctness']
    ).agg(
        robust_count=('is_robust', 'sum'),
        consistency_count=('is_consistency', 'sum'),
        n_runs=('LAA_source', 'count')
    ).reset_index()

    grouped['robust_rate'] = (
        grouped['robust_count'] / grouped['n_runs']
    )

    grouped['cell_text'] = (
        r'$\frac{'
        + grouped['robust_count'].astype(int).astype(str)
        + '}{'
        + grouped['consistency_count'].astype(int).astype(str)
        + '}$'
    )

    table = grouped.pivot(
        index='prediction_correctness',
        columns='required_algorithm_correctness',
        values='cell_text'
    )

    table = table.sort_index().reindex(
        sorted(table.columns),
        axis=1
    )

    csv_output = os.path.join(
        output_folder,
        'laa_source_count_table.csv'
    )

    image_output = os.path.join(
        output_folder,
        'laa_source_count_table.png'
    )

    table.to_csv(csv_output)

    row_values = list(table.index)
    col_values = list(table.columns)

    row_label_w = 2.4
    cell_w = 1.15
    cell_h = 0.85
    header_h = 0.7

    total_w = row_label_w + len(col_values) * cell_w
    total_h = header_h + len(row_values) * cell_h

    fig, ax = plt.subplots(figsize=figsize)

    ax.set_xlim(0, total_w)

    # More space at the bottom for the note,
    # and more space at the top for clean title/caption spacing.
    ax.set_ylim(-1.25, total_h + 2.1)

    ax.axis('off')

    ax.text(
        total_w / 2,
        total_h + 1.75,
        f'LAA Source Selection Counts — {dataset_name}',
        ha='center',
        va='center',
        fontsize=15,
        fontweight='bold'
    )

    ax.text(
        total_w / 2,
        total_h + 1.25,
        r'Each cell shows $\frac{\# Robustness}{\# Consistency}$ over repeated runs',
        ha='center',
        va='center',
        fontsize=12
    )

    ax.text(
    total_w / 2,
    total_h + 0.75,
    r'Rows = true prediction correctness probability; columns = prediction correctness probability required by the algorithm',
    ha='center',
    va='center',
    fontsize=10
)

    ax.add_patch(Rectangle(
        (0, total_h - header_h),
        row_label_w,
        header_h,
        facecolor='#dce6f2',
        edgecolor='black'
    ))

    ax.text(
        row_label_w / 2,
        total_h - header_h / 2,
        'Prediction\nprobability',
        ha='center',
        va='center',
        fontsize=9,
        fontweight='bold'
    )

    for j, col in enumerate(col_values):
        x0 = row_label_w + j * cell_w

        ax.add_patch(Rectangle(
            (x0, total_h - header_h),
            cell_w,
            header_h,
            facecolor='#dce6f2',
            edgecolor='black'
        ))

        ax.text(
            x0 + cell_w / 2,
            total_h - header_h / 2,
            f'{col:.2f}',
            ha='center',
            va='center',
            fontsize=9,
            fontweight='bold'
        )

    for i, row in enumerate(row_values):
        y0 = total_h - header_h - (i + 1) * cell_h

        ax.add_patch(Rectangle(
            (0, y0),
            row_label_w,
            cell_h,
            facecolor='#f2f2f2',
            edgecolor='black'
        ))

        ax.text(
            row_label_w / 2,
            y0 + cell_h / 2,
            f'{row:.2f}',
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold'
        )

        for j, col in enumerate(col_values):
            x0 = row_label_w + j * cell_w

            subset = grouped[
                (grouped['prediction_correctness'] == row)
                & (grouped['required_algorithm_correctness'] == col)
            ]

            if len(subset) == 0:
                text = ''
                facecolor = 'white'
            else:
                text = subset['cell_text'].iloc[0]
                robust_rate = subset['robust_rate'].iloc[0]

                # Green = Consistency majority
                # Red = Robustness majority
                facecolor = '#f4cccc' if robust_rate >= 0.5 else '#d9ead3'

            ax.add_patch(Rectangle(
                (x0, y0),
                cell_w,
                cell_h,
                facecolor=facecolor,
                edgecolor='black'
            ))

            ax.text(
                x0 + cell_w / 2,
                y0 + cell_h / 2,
                text,
                ha='center',
                va='center',
                fontsize=18,
                fontweight='bold'
            )

    ax.text(
    total_w / 2,
    -0.55,
    'Green = Consistency majority    |    Red = Robustness majority\n'
    'Note: For the algorithm to work well in theory, the true prediction correctness probability\n'
    'should be at least the prediction correctness probability required by the algorithm.',
    ha='center',
    va='center',
    fontsize=9
)

    plt.savefig(
        image_output,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f'Saved CSV table to: {csv_output}')
    print(f'Saved image table to: {image_output}')

    return table
# Plot_LAA_vs_Greedy_Set_Cover("Experiments/LAA_vs_Greedy_Set_Cover/Real_Data/experiment_results_LAA_vs_Greedy_eps_alg_20/summary.csv","Experiments/LAA_vs_Greedy_Set_Cover/Real_Data/experiment_results_LAA_vs_Greedy_eps_alg_20")

# Plot_Streaming_Set_Cover_LAA_Generated_data(
#     summary_csv="Experiments/LAA_vs_Greedy_Set_Cover/Generated_Data/experiment_results_LAA_vs_Greedy_eps_alg_20/summary.csv",
#     generated_data_folder="Data/Generated_data",
#     output_folder="Experiments/LAA_vs_Greedy_Set_Cover/Generated_Data/experiment_results_LAA_vs_Greedy_eps_alg_20/",
#     epsilon=0.2
# )

MV_Greedy_Coverage_Plot_From_100()