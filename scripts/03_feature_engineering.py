"""
Engineer calendar, lag, and rolling window features for daily sales forecasting.
"""

from pathlib import Path
import pandas as pd


def load_sorted_sales(csv_path: Path) -> pd.DataFrame:
    """
    Load daily sales data and sort chronologically.

    Args:
        csv_path: Path to raw daily sales CSV file.

    Returns:
        Chronologically sorted DataFrame with datetime index/column.
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if not df["date"].is_unique:
        raise ValueError("Duplicate dates found in raw sales data.")
    if df["units_sold"].isna().any():
        raise ValueError("Missing values found in units_sold.")

    # Fail loudly if any calendar day is missing so lag and rolling windows stay aligned
    gaps = df["date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("Non-daily date gaps detected in sales data.")
    
    return df


def create_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create non-leaky calendar, lag, and rolling demand features.

    Args:
        df: Chronologically sorted daily sales DataFrame.

    Returns:
        DataFrame with engineered features and rows with missing lags dropped.
    """
    featured = df.copy()

    # Calendar features capture weekly and annual cycles
    featured["day_of_week"] = featured["date"].dt.dayofweek
    featured["month"] = featured["date"].dt.month
    featured["is_weekend"] = (featured["day_of_week"] >= 4).astype(int)

    # Lag features reflect past demand without peeking into future rows
    featured["lag_1"] = featured["units_sold"].shift(1)
    featured["lag_7"] = featured["units_sold"].shift(7)

    # Shift before rolling so today's target never leaks into today's features
    featured["rolling_mean_7"] = (
        featured["units_sold"].shift(1).rolling(window=7).mean()
    )

    # Drop initial rows where lag/rolling windows are incomplete
    featured = featured.dropna().reset_index(drop=True)
    
    expected_rows = len(df) - 7
    if len(featured) != expected_rows:
        raise ValueError(
            f"Unexpected row count after lag drop: expected {expected_rows}, got {len(featured)}."
        )

    return featured 

def main() -> None:
    """
    Build time-series feature set and save it to disk.
    """
    raw_path = Path("data/raw/daily_sales_demand.csv")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "sales_features.csv"

    df_raw = load_sorted_sales(raw_path)
    df_features = create_time_series_features(df_raw)
    df_features.to_csv(output_path, index=False)

    print(f"Saved engineered features to: {output_path}")
    print(f"Shape: {df_features.shape}")
    print("\n--- Columns ---")
    print(list(df_features.columns))
    print("\n--- Missing Values ---")
    print(df_features.isnull().sum())


if __name__ == "__main__":
    main()

