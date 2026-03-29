from pathlib import Path
from typing import Sequence
import matplotlib.pyplot as plt
import pandas as pd


def aggregate_ghost_counts_by_day(
    input_csv_path: str | Path,
    output_csv_path: str | Path | None = None,
    date_column: str = "report_date",
) -> pd.DataFrame:
    """Aggregate one-hot ghost columns into daily ghost counts."""
    df = pd.read_csv(input_csv_path)

    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found in dataset.")

    ghost_columns = [column for column in df.columns if column != date_column]

    daily_counts = (
        df.groupby(date_column, as_index=False)[ghost_columns]
        .sum()
        .sort_values(date_column)
    )

    # Keep ghost counts as integer counts.
    daily_counts[ghost_columns] = daily_counts[ghost_columns].astype(int)

    if output_csv_path is not None:
        daily_counts.to_csv(output_csv_path, index=False)

    return daily_counts


def aggregate_ghost_counts_by_n_days(
    daily_counts: pd.DataFrame,
    days: int = 7,
    date_column: str = "report_date",
) -> pd.DataFrame:
    """Aggregate daily ghost counts into N-day buckets."""
    if date_column not in daily_counts.columns:
        raise ValueError(f"Date column '{date_column}' not found in daily counts dataset.")

    ghost_columns = [column for column in daily_counts.columns if column != date_column]
    aggregated = daily_counts.copy()
    aggregated[date_column] = pd.to_datetime(aggregated[date_column])

    start_date = aggregated[date_column].min()
    bucket_offsets = (aggregated[date_column] - start_date).dt.days // days
    aggregated[date_column] = start_date + pd.to_timedelta(bucket_offsets * days, unit="D")

    return (
        aggregated.groupby(date_column, as_index=False)[ghost_columns]
        .sum()
        .sort_values(date_column)
    )


def plot_ghost_pick_ratios_over_time(
    daily_counts_csv_path: str | Path,
    output_image_path: str | Path,
    date_column: str = "report_date",
    ghost_types: Sequence[str] | None = None,
    bucket_days: int = 7,
) -> pd.DataFrame:
    """Plot N-day aggregated ghost pick ratios over time (one line per ghost)."""
    daily_counts = pd.read_csv(daily_counts_csv_path)
    bucketed_counts = aggregate_ghost_counts_by_n_days(
        daily_counts,
        days=bucket_days,
        date_column=date_column,
    )

    all_ghost_columns = [column for column in bucketed_counts.columns if column != date_column]
    if ghost_types is None:
        selected_ghost_columns = all_ghost_columns
    else:
        selected_ghost_columns = list(ghost_types)
        invalid_ghosts = [ghost for ghost in selected_ghost_columns if ghost not in all_ghost_columns]
        if invalid_ghosts:
            raise ValueError(
                f"Unknown ghost types: {invalid_ghosts}. Available ghost types: {all_ghost_columns}"
            )

    if not selected_ghost_columns:
        raise ValueError("ghost_types cannot be an empty list.")

    bucketed_counts[date_column] = pd.to_datetime(bucketed_counts[date_column])

    row_totals = bucketed_counts[all_ghost_columns].sum(axis=1)
    ratio_df = bucketed_counts.copy()
    ratio_df[all_ghost_columns] = bucketed_counts[all_ghost_columns].div(row_totals, axis=0)

    plt.figure(figsize=(16, 9))
    for ghost in selected_ghost_columns:
        plt.plot(ratio_df[date_column], ratio_df[ghost], linewidth=1.2, label=ghost)

    plt.title(f"Ghost Pick Ratio by {bucket_days}-Day Bucket")
    plt.xlabel("Day")
    plt.ylabel("Ghost Pick Ratio")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0, ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=200)
    plt.close()

    return ratio_df[[date_column, *selected_ghost_columns]]


if __name__ == "__main__":
    input_path = Path("dataset/zn_ghost_types.csv")
    daily_counts_output_path = Path("dataset/zn_ghost_types_daily_counts.csv")
    chart_output_path = Path("dataset/zn_ghost_pick_ratio_by_day.png")

    aggregate_ghost_counts_by_day(input_path, daily_counts_output_path)
    plot_ghost_pick_ratios_over_time(daily_counts_output_path, chart_output_path)
