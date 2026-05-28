from helpers_plotting import *

def mv_greedy_coverage_plot_from_100(
    no_shuffled_csv: str | Path = "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv",
    shuffled_csv: str | Path = "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_shuffled.csv",
    output_folder: str | Path = "test",
    max_k: int = 100,
    k_threshold: int | None = 100,
) -> dict[str, pd.DataFrame]:
    """Generate MV-vs-Greedy coverage summaries and plots."""
    output_folder = ensure_dir(output_folder)
    effective_k = min(max_k, k_threshold) if k_threshold is not None else max_k
    ratio_ylim = (0.70, 1.05)

    print(f"Using effective_k = {effective_k}")

    shuffled_result = load_mv_greedy_csv(shuffled_csv, effective_k)
    shuffled_result = summarize_shuffle_counts(shuffled_result)

    raw_10_summary = handle_10_shuffle_case(shuffled_result, output_folder, effective_k, ratio_ylim)
    ratio_100_summary = handle_100_shuffle_case(shuffled_result, output_folder, effective_k, ratio_ylim)
    success_1000_summary, ratio_1000_summary = handle_1000_shuffle_case(
        shuffled_result, output_folder, effective_k, ratio_ylim
    )
    other_shuffle_summary = handle_other_shuffle_counts(shuffled_result, output_folder, effective_k)
    no_shuffle_result, no_shuffle_summary = handle_no_shuffle_summary(
        no_shuffled_csv, output_folder, effective_k, ratio_ylim
    )

    print("Done.")
    return {
        "shuffled": shuffled_result,
        "raw_10_summary": raw_10_summary,
        "ratio_100_summary": ratio_100_summary,
        "success_1000_summary": success_1000_summary,
        "ratio_1000_group_summary": ratio_1000_summary,
        "other_shuffle_summary": other_shuffle_summary,
        "no_shuffle": no_shuffle_result,
        "no_shuffle_summary": no_shuffle_summary,
    }

def Real_dataset_stats_plotting(
    input_folder: str | Path,
    output_folder: str | Path = "Experiments/Dataset_Stats",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create dataset-statistics CSV files and table images."""
    output_folder = ensure_dir(output_folder)
    size_df, freq_df = compute_dataset_statistics(input_folder)

    size_csv = output_folder / "dataset_size_stats.csv"
    freq_csv = output_folder / "dataset_frequency_density_stats.csv"
    size_df.to_csv(size_csv, index=False)
    freq_df.to_csv(freq_csv, index=False)
    print(f"Saved: {size_csv}")
    print(f"Saved: {freq_csv}")

    size_table_img = output_folder / "dataset_size_stats_table.png"
    freq_table_img = output_folder / "dataset_frequency_density_stats_table.png"

    save_table_image(size_df, "Dataset Size and Set Size Statistics", size_table_img)
    save_table_image(freq_df, "Element Frequency and Density Statistics", freq_table_img)

    page_folder = output_folder / "pages"
    size_pages = save_table_pages(size_df, "Dataset Size and Set Size Statistics", "dataset_size_stats", page_folder)
    freq_pages = save_table_pages(
        freq_df,
        "Element Frequency and Density Statistics",
        "dataset_frequency_density_stats",
        page_folder,
    )

    combined_folder = output_folder / "combined_pages"
    save_combined_page_images(size_pages, freq_pages, combined_folder)

    print("Done.")
    print(f"Size stats CSV: {size_csv}")
    print(f"Frequency/density stats CSV: {freq_csv}")
    print(f"Size table image: {size_table_img}")
    print(f"Frequency/density table image: {freq_table_img}")
    print(f"Split pages: {page_folder}")
    print(f"Combined pages: {combined_folder}")

    return size_df, freq_df

def plot_laa_vs_greedy_set_cover_real_Data(
    input_csv: str | Path,
    input_folder: str | Path,
    output_folder: str | Path,
    epsilon: float = 0.2,
) -> pd.DataFrame:
    """Generate LAA-vs-Greedy set-cover summary files and comparison table."""
    import math

    output_folder = ensure_dir(output_folder)
    df = load_csvs(input_csv)

    required_columns = [
        "dataset",
        "laa_valid",
        "greedy_valid",
        "laa_picked",
        "greedy_picked",
        "robust_valid",
        "robust_picked",
    ]
    require_columns(df, required_columns, input_csv)

    # Compute dataset statistics from the real dataset folder
    size_stats_df, _ = compute_dataset_statistics(input_folder)

    if size_stats_df.empty:
        raise RuntimeError(f"No dataset statistics found in input folder: {input_folder}")

    required_stats_columns = [
        "dataset",
        "|U|",
        "|S|",
        "set_size_max",
    ]
    require_columns(size_stats_df, required_stats_columns, input_folder)

    # Add max set size to the main experiment dataframe by matching dataset name
    df = df.merge(
        size_stats_df[["dataset", "|U|", "|S|", "set_size_max"]],
        on="dataset",
        how="left",
        validate="many_to_one",
    )

    if df["set_size_max"].isna().any():
        missing = sorted(df.loc[df["set_size_max"].isna(), "dataset"].unique())
        raise RuntimeError(
            "Some datasets in the experiment CSV were not found in the input folder: "
            + ", ".join(missing)
        )

    df = df[
        (df["laa_valid"].astype(str).str.upper() == "YES")
        & (df["greedy_valid"].astype(str).str.upper() == "YES")
    ].copy()

    if df.empty:
        raise RuntimeError("No valid LAA and Greedy rows found.")

    df["laa_solution"] = df["laa_picked"]
    df["greedy_solution"] = df["greedy_picked"]
    df["greedy_over_laa_rate"] = safe_ratio(
        df["greedy_solution"],
        df["laa_solution"],
    )

    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["greedy_over_laa_rate"]
    )

    stats = {
        "mean": df["greedy_over_laa_rate"].mean(),
        "std": df["greedy_over_laa_rate"].std(),
        "min": df["greedy_over_laa_rate"].min(),
        "max": df["greedy_over_laa_rate"].max(),
        "median": df["greedy_over_laa_rate"].median(),
        "runs": len(df),
        "mean_laa_solution": df["laa_solution"].mean(),
        "mean_greedy_solution": df["greedy_solution"].mean(),
        "min_laa_solution": df["laa_solution"].min(),
        "min_greedy_solution": df["greedy_solution"].min(),
        "max_laa_solution": df["laa_solution"].max(),
        "max_greedy_solution": df["greedy_solution"].max(),
    }

    stats_df = pd.DataFrame([stats])

    stats_csv = output_folder / "LAA_vs_Greedy_SetCover_stats.csv"
    processed_csv = output_folder / "LAA_vs_Greedy_SetCover_processed.csv"

    stats_df.to_csv(stats_csv, index=False)
    df.to_csv(processed_csv, index=False)

    print(f"Saved: {stats_csv}")
    print(f"Saved: {processed_csv}")

    table_df = df[
        (df["laa_valid"].astype(str).str.upper() == "YES")
        & (df["robust_valid"].astype(str).str.upper() == "YES")
    ].copy()

    table_df = table_df.sort_values(by="dataset", ascending=True)

    def compute_threshold(n: int) -> int:
        threshold = math.ceil((epsilon ** -2) * 4 * math.sqrt(20) * math.sqrt(n))
        return threshold

    table_df["threshold"] = table_df["set_size_max"].apply(
        lambda n: compute_threshold(int(n))
    )

    comparison_df = pd.DataFrame(
        {
            "Dataset": table_df["dataset"],
            "Max set size": table_df["set_size_max"].astype(int),
            r"O(sqrt(n) * epsilon^-2)": table_df["threshold"].astype(int),
            "Without Prediction (SSY)": table_df["robust_picked"],
            "With Prediction (D1)": table_df["laa_picked"],
            "With Prediction / Without Prediction": safe_ratio(
                table_df["laa_picked"],
                table_df["robust_picked"],
            ).round(4),
        }
    )

    comparison_csv = output_folder / "comparison_table.csv"
    comparison_df.to_csv(comparison_csv, index=False)
    print(f"Saved: {comparison_csv}")

    fig_height = max(2, 0.45 * len(comparison_df))
    fig, ax = plt.subplots(figsize=(16, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=comparison_df.values,
        colLabels=comparison_df.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)

    plt.title(
        f"Comparison of D1 (with prediction) and SSY (without prediction) with ε = {epsilon}",
        fontsize=13,
        pad=20,
    )

    save_current_figure(output_folder / "comparison_table.png")

    print("Done.")
    return stats_df

def plot_streaming_set_cover_laa_generated_data(
    summary_csv: str | Path,
    generated_data_folder: str | Path,
    output_folder: str | Path,
    epsilon: float = 0.2,
) -> pd.DataFrame:
    """
    Create two tables for generated set-cover data.

    Table 1:
        LAA / Greedy

    Table 2:
        Grouped by number of high-degree sets.
        With prediction / Without prediction.

    Definitions:
        without_prediction = robust_picked
        with_prediction    = min(robust_picked, consistent_picked)
        greedy_solution    = greedy_picked
    """

    output_folder = ensure_dir(output_folder)
    df = pd.read_csv(summary_csv)

    required_columns = [
        "dataset",
        "n",
        "robust_valid",
        "consistent_valid",
        "greedy_valid",
        "robust_picked",
        "consistent_picked",
        "greedy_picked",
    ]
    require_columns(df, required_columns, summary_csv)

    # Keep only rows where robust, consistent, and greedy are valid.
    df = df[
        (df["robust_valid"].astype(str).str.upper() == "YES")
        & (df["consistent_valid"].astype(str).str.upper() == "YES")
        & (df["greedy_valid"].astype(str).str.upper() == "YES")
    ].copy()

    if df.empty:
        raise RuntimeError("No valid rows found.")

    
    numeric_columns = [
        "n",
        "robust_picked",
        "consistent_picked",
        "greedy_picked",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=numeric_columns)

    if df.empty:
        raise RuntimeError("No usable numeric rows found.")

    # ------------------------------------------------------------
    # Define the three solutions explicitly
    # ------------------------------------------------------------

    df["without_prediction"] = df["robust_picked"]

    df["with_prediction"] = df[
        ["robust_picked", "consistent_picked"]
    ].min(axis=1)

    df["greedy_solution"] = df["greedy_picked"]

    # Remove invalid denominator rows.
    df = df[
        (df["without_prediction"] > 0)
        & (df["greedy_solution"] > 0)
    ].copy()

    if df.empty:
        raise RuntimeError("No rows with positive denominators found.")

    # ------------------------------------------------------------
    # Match generated .txt files to CSV rows
    # ------------------------------------------------------------

    df["base_dataset"] = (
        df["dataset"]
        .astype(str)
        .str.replace(r"_shuffle_\d+$", "", regex=True)
    )

    high_df = compute_high_degree_rows(
        df,
        generated_data_folder,
        epsilon,
    )

    df = df.merge(
        high_df,
        on="base_dataset",
        how="inner",
    )

    if df.empty:
        raise RuntimeError(
            "No matching dataset names between summary CSV and generated txt files."
        )

    # ------------------------------------------------------------
    # Table 2:
    # With prediction / Without prediction
    # ------------------------------------------------------------

    df["with_over_without"] = safe_ratio(
        df["with_prediction"],
        df["without_prediction"],
    )

    df = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["with_over_without"])
    )

    grouped = (
        df.groupby("num_high_degree_sets")
        .agg(
            number_of_instances=("with_over_without", "count"),
            min_with_without=("with_over_without", "min"),
            max_with_without=("with_over_without", "max"),
            mean_with_without=("with_over_without", "mean"),
        )
        .reset_index()
        .sort_values("num_high_degree_sets")
    )

    grouped = grouped.rename(
        columns={
            "num_high_degree_sets": "Number of high-degree sets",
            "number_of_instances": "Number of instances",
            "min_with_without": "Min With Prediction / Without Prediction",
            "max_with_without": "Max With Prediction / Without Prediction",
            "mean_with_without": "Mean With Prediction / Without Prediction",
        }
    )

    grouped_csv = output_folder / "grouped_high_degree_comparison_table.csv"
    grouped.to_csv(grouped_csv, index=False)
    print(f"Saved: {grouped_csv}")

    display_df = grouped.copy()

    display_df["Number of high-degree sets"] = (
        display_df["Number of high-degree sets"]
        .astype(int)
    )

    display_df["Number of instances"] = (
        display_df["Number of instances"]
        .astype(int)
    )

    for column in [
        "Min With Prediction / Without Prediction",
        "Max With Prediction / Without Prediction",
        "Mean With Prediction / Without Prediction",
    ]:
        display_df[column] = display_df[column].round(4)

    fig_height = max(3, 0.45 * len(display_df) + 1.5)

    fig, ax = plt.subplots(figsize=(15, fig_height))
    ax.axis("off")

    ax.set_title(
        "Comparison of D1 (with prediction) and SSY (without prediction)\n"
        f"Grouped by Number of High-Degree Sets, ε = {epsilon}",
        fontsize=13,
        pad=20,
    )

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.1, 1.4)

    save_current_figure(
        output_folder / "grouped_high_degree_comparison_table.png"
    )

    # ------------------------------------------------------------
    # Table 1:
    # LAA / Greedy
    # ------------------------------------------------------------

    df["laa_over_greedy"] = safe_ratio(
        df["with_prediction"],
        df["greedy_solution"],
    )

    greedy_df = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["laa_over_greedy"])
        .copy()
    )

    if greedy_df.empty:
        raise RuntimeError("No valid LAA / Greedy rows found.")

    laa_greedy_table = pd.DataFrame(
        {
            "Metric": [
                "Mean",
                "Std",
                "Min",
                "Max",
                "Median",
                "Number of instances",
            ],
            "LAA / Greedy": [
                greedy_df["laa_over_greedy"].mean(),
                greedy_df["laa_over_greedy"].std(),
                greedy_df["laa_over_greedy"].min(),
                greedy_df["laa_over_greedy"].max(),
                greedy_df["laa_over_greedy"].median(),
                len(greedy_df),
            ],
        }
    )

    laa_greedy_csv = output_folder / "laa_over_greedy_table.csv"
    laa_greedy_table.to_csv(laa_greedy_csv, index=False)
    print(f"Saved: {laa_greedy_csv}")

    display_laa_greedy = laa_greedy_table.copy()

    display_laa_greedy["LAA / Greedy"] = (
        display_laa_greedy["LAA / Greedy"]
        .astype(float)
        .map(lambda x: f"{x:.4f}")
    )

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")

    ax.set_title(
        "Comparison Between LAA and Greedy Across Generated Instances",
        fontsize=13,
        pad=20,
    )

    table = ax.table(
        cellText=display_laa_greedy.values,
        colLabels=display_laa_greedy.columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    save_current_figure(
        output_folder / "laa_over_greedy_table.png"
    )

    print("Done.")
    return grouped


def create_laa_source_rate_table(
    csv_path: str | Path,
    output_folder: str | Path,
    figsize: tuple[float, float] = (10, 4.8),
) -> pd.DataFrame:
    """Create a table showing Robustness/Consistency source-selection counts."""
    output_folder = ensure_dir(output_folder)
    df = pd.read_csv(csv_path)
    required_columns = ["dataset", "LAA_source", "LAA_epsilon", "oracle_epsilon"]
    require_columns(df, required_columns, csv_path)

    df = df[required_columns].copy()
    dataset_name = df["dataset"].iloc[0]
    df["prediction_correctness"] = 0.5 + df["oracle_epsilon"]
    df["required_algorithm_correctness"] = 0.5 + df["LAA_epsilon"]
    df["source_clean"] = df["LAA_source"].astype(str).str.lower()
    df["is_robust"] = df["source_clean"].eq("robust")
    df["is_consistency"] = df["source_clean"].isin(["pythia", "consistency"])

    grouped = (
        df.groupby(["prediction_correctness", "required_algorithm_correctness"])
        .agg(
            robust_count=("is_robust", "sum"),
            consistency_count=("is_consistency", "sum"),
            n_runs=("LAA_source", "count"),
        )
        .reset_index()
    )
    grouped["robust_rate"] = grouped["robust_count"] / grouped["n_runs"]
    grouped["cell_text"] = (
        r"$\frac{"
        + grouped["robust_count"].astype(int).astype(str)
        + "}{"
        + grouped["consistency_count"].astype(int).astype(str)
        + "}$"
    )

    table = grouped.pivot(
        index="prediction_correctness",
        columns="required_algorithm_correctness",
        values="cell_text",
    )
    table = table.sort_index().reindex(sorted(table.columns), axis=1)

    csv_output = output_folder / "laa_source_count_table.csv"
    image_output = output_folder / "laa_source_count_table.png"
    table.to_csv(csv_output)
    print(f"Saved CSV table to: {csv_output}")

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
    ax.set_ylim(-1.25, total_h + 2.1)
    ax.axis("off")

    ax.text(total_w / 2, total_h + 1.75, f"LAA Source Selection Counts — {dataset_name}", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(total_w / 2, total_h + 1.25, r"Each cell shows $\frac{\# Robustness}{\# Consistency}$ over repeated runs", ha="center", va="center", fontsize=12)
    ax.text(total_w / 2, total_h + 0.75, "Rows = true prediction correctness probability; columns = prediction correctness probability required by the algorithm", ha="center", va="center", fontsize=10)

    ax.add_patch(Rectangle((0, total_h - header_h), row_label_w, header_h, facecolor="#dce6f2", edgecolor="black"))
    ax.text(row_label_w / 2, total_h - header_h / 2, "Prediction\nprobability", ha="center", va="center", fontsize=9, fontweight="bold")

    for j, col in enumerate(col_values):
        x0 = row_label_w + j * cell_w
        ax.add_patch(Rectangle((x0, total_h - header_h), cell_w, header_h, facecolor="#dce6f2", edgecolor="black"))
        ax.text(x0 + cell_w / 2, total_h - header_h / 2, f"{col:.2f}", ha="center", va="center", fontsize=9, fontweight="bold")

    for i, row in enumerate(row_values):
        y0 = total_h - header_h - (i + 1) * cell_h
        ax.add_patch(Rectangle((0, y0), row_label_w, cell_h, facecolor="#f2f2f2", edgecolor="black"))
        ax.text(row_label_w / 2, y0 + cell_h / 2, f"{row:.2f}", ha="center", va="center", fontsize=10, fontweight="bold")

        for j, col in enumerate(col_values):
            x0 = row_label_w + j * cell_w
            subset = grouped[
                (grouped["prediction_correctness"] == row)
                & (grouped["required_algorithm_correctness"] == col)
            ]

            if subset.empty:
                text = ""
                facecolor = "white"
            else:
                text = subset["cell_text"].iloc[0]
                robust_rate = subset["robust_rate"].iloc[0]
                facecolor = "#f4cccc" if robust_rate >= 0.5 else "#d9ead3"

            ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor=facecolor, edgecolor="black"))
            ax.text(x0 + cell_w / 2, y0 + cell_h / 2, text, ha="center", va="center", fontsize=18, fontweight="bold")

    ax.text(
        total_w / 2,
        -0.55,
        "Green = Consistency majority    |    Red = Robustness majority\n"
        "Note: For the algorithm to work well in theory, the true prediction correctness probability\n"
        "should be at least the prediction correctness probability required by the algorithm.",
        ha="center",
        va="center",
        fontsize=9,
    )

    save_current_figure(image_output, tight=False)
    return table

def all_plotting_test():
#     mv_greedy_coverage_plot_from_100(
#     "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv" ,
#     "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_shuffled.csv" ,
#     "test",

# )
    # Real_dataset_stats_plotting("Data/Real_Data","test")
    plot_laa_vs_greedy_set_cover_real_Data("Experiments/LAA_vs_Greedy_Set_Cover/Real_Data/experiment_results_LAA_vs_Greedy_eps_alg_20/summary.csv","Data/Real_Data","Experiments/LAA_vs_Greedy_Set_Cover/Real_Data")
    plot_streaming_set_cover_laa_generated_data("Experiments/LAA_vs_Greedy_Set_Cover/Generated_Data/experiment_results_LAA_vs_Greedy_eps_alg_20/summary.csv","Data/Generated_data","Experiments/LAA_vs_Greedy_Set_Cover/Generated_Data")
    # create_laa_source_rate_table("Experiments/MV_vs_LAA/Algorithmrequires_0.7_to_0.79/pumsb_LAA_Source.csv","test")
    # create_laa_source_rate_table("Experiments/MV_vs_LAA/Algorithms_requires_0.9_to_0.99/pumsb_LAA_Source.csv","test")
all_plotting_test()