"""
Explore temporal patterns, seasonality, and promotion lift in daily sales data.
"""

from pathlib import Path
import pandas as pd


def load_sales_data(csv_path: Path) -> pd.DataFrame:
    """
    Load daily sales data and parse the date column as datetime.

    Args:
        csv_path: Path to the raw daily sales CSV file.

    Returns:
        A time-sorted pandas DataFrame with a parsed datetime column.
    """
    # Parse date column explicitly and sort chronologically
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df =  df.sort_values("date").reset_index(drop=True)

    assert df["date"].is_unique, "Duplicate dates found in raw sales data. "
    assert df["units_sold"].notna().all(), "Missing values found in units_sold. "

    return df 


def summarize_sales_patterns(df: pd.DataFrame) -> None:
    """
    Print date range, yearly growth, day-of-week averages, and promo impact.

    Args:
        df: Chronologically sorted daily sales DataFrame.
    """
    print(f"Date Range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Total Records: {len(df)}")
    print(f"Overall Mean Daily Units Sold: {df['units_sold'].mean():.2f}\n")

    # Compare average units sold across calendar years to check trend
    yearly_summary = df.groupby(df["date"].dt.year)["units_sold"].mean()
    print("--- Mean Units Sold by Year ---")
    print(yearly_summary.round(2))

    # Inspect weekly seasonality across days of the week
    day_order = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ]
    dow_summary = (
        df.groupby(df["date"].dt.day_name())["units_sold"]
        .agg(["mean", "std", "min", "max"])
        .reindex(day_order)
    )
    print("\n--- Mean Units Sold by Day of Week ---")
    print(dow_summary.round(2))

    # Compare sales on promotional vs. non-promotional days
    promo_summary = df.groupby("promo_flag")["units_sold"].agg(["count", "mean", "std"])
    print("\n--- Units Sold Summary by Promo Flag ---")
    print(promo_summary.round(2))


def main() -> None:
    """
    Run exploratory time-series analysis on daily sales demand.
    """
    csv_path = Path("data/raw/daily_sales_demand.csv")
    df = load_sales_data(csv_path)
    summarize_sales_patterns(df)


if __name__ == "__main__":
    main()

