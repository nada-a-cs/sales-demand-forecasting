"""
Generate synthetic daily sales demand data with trend and seasonality.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_sales_dataframe(days: int = 730, seed: int = 42) -> pd.DataFrame:
    """
    Create a daily retail sales demand dataset with realistic time-series patterns.

    Args:
        days: Number of consecutive daily observations to generate.
        seed: Random seed for reproducible data generation.

    Returns:
        A pandas DataFrame containing date, units_sold, unit_price, and promo_flag.
    """
    
    rng = np.random.default_rng(seed)

    # Create consecutive daily dates starting from January 1, 2024
    dates = pd.date_range(start="2024-01-01", periods=days, freq="D")
    day_index = np.arange(days)

    
    trend = 120.0 + 0.08 * day_index

    # Weekly seasonality: higher demand toward weekend days
    day_of_week = dates.dayofweek.to_numpy()
    weekly_effect = np.where(day_of_week >= 4, 22.0, -6.0)

    # Annual seasonality: smooth yearly wave peaking mid-to-late year
    yearly_effect = 18.0 * np.sin(2 * np.pi * day_index / 365.25)

    # Random promotional campaigns affecting ~15% of days
    promo_flag = (rng.random(days) < 0.15).astype(int)
    promo_lift = promo_flag * 30.0

    # Random daily noise clipped so demand stays realistic and positive
    noise = rng.normal(loc=0.0, scale=12.0, size=days)
    units_sold = np.maximum(
        20,
        np.round(trend + weekly_effect + yearly_effect + promo_lift + noise),
    ).astype(int)

    
    unit_price = np.round(rng.uniform(45.0, 55.0, size=days), 2)

    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "units_sold": units_sold,
        "unit_price": unit_price,
        "promo_flag": promo_flag,
    })

def main() -> None:
    """
    Generate and save raw daily sales demand data to CSV.
    """
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "daily_sales_demand.csv"

    df_sales = generate_sales_dataframe(days=730, seed=42)
    df_sales.to_csv(output_path, index=False)

    print(f"Saved raw sales dataset to: {output_path}")
    print(f"Shape: {df_sales.shape}")
    print("\n--- First 5 Rows ---")
    print(df_sales.head())
    print("\n--- Missing Values ---")
    print(df_sales.isnull().sum())


if __name__ == "__main__":
    main()