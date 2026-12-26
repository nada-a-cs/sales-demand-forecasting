"""
Export test-set sales demand forecasts and error metrics to CSV.
"""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge


def load_featured_sales(csv_path: Path) -> pd.DataFrame:
    """
    Load engineered daily sales dataset sorted chronologically.

    Args:
        csv_path: Path to processed sales features CSV file.

    Returns:
        Chronologically sorted pandas DataFrame.
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if not df["date"].is_unique:
        raise ValueError("Duplicate dates found in featured sales data.")
    if df.isna().any().any():
        raise ValueError("Missing values found in featured sales data.")

    return df


def main() -> None:
    """
    Train Ridge forecaster on historical split and export test forecasts.
    """
    data_path = Path("data/processed/sales_features.csv")
    df = load_featured_sales(data_path)

    feature_cols = [col for col in df.columns if col not in {"date", "units_sold"}]
    target_col = "units_sold"

    # Keep strict chronological split without shuffling
    split_index = int(len(df) * 0.8)
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:].copy()

    x_train, y_train = train_df[feature_cols], train_df[target_col]
    x_test, y_test = test_df[feature_cols], test_df[target_col]

    # Fit best-performing model on training window
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(x_train, y_train)
    test_preds = model.predict(x_test)

    # Assemble clean forecast output table for reporting and analysis
    forecast_df = pd.DataFrame({
        "date": test_df["date"].dt.strftime("%Y-%m-%d"),
        "actual_units": y_test.astype(int).to_numpy(),
        "predicted_units": test_preds.round(2),
    })
    forecast_df["error"] = (forecast_df["actual_units"] - forecast_df["predicted_units"]).round(2)
    forecast_df["abs_error"] = forecast_df["error"].abs().round(2)

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sales_forecasts.csv"
    forecast_df.to_csv(output_path, index=False)

    print(f"Saved forecast results to: {output_path}")
    print(f"Forecast rows: {len(forecast_df)}")
    print("\n--- First 5 Forecast Rows ---")
    print(forecast_df.head().to_string(index=False))


if __name__ == "__main__":
    main()
