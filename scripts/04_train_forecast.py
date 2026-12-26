"""
Train and evaluate time-series forecasting models on daily sales demand.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error


def load_featured_sales(csv_path: Path) -> pd.DataFrame:
    """
    Load engineered sales features sorted chronologically by date.

    Args:
        csv_path: Path to the processed sales features CSV file.

    Returns:
        Chronologically sorted DataFrame ready for temporal train-test split.
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if not df["date"].is_unique:
        raise ValueError("Duplicate dates found in featured sales data.")
    if df.isna().any().any():
        raise ValueError("Missing values found in featured sales data.")

    return df

def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """
    Compute MAE, RMSE, and MAPE for regression/forecasting predictions.

    Args:
        y_true: Actual observed daily units sold.
        y_pred: Model-predicted daily units sold.

    Returns:
        Dictionary containing MAE, RMSE, and MAPE scores.
    """
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def main() -> None:
    """
    Run chronological split, model training, and forecast evaluation.
    """
    data_path = Path("data/processed/sales_features.csv")
    df = load_featured_sales(data_path)

    # Exclude date and target column from model input features
    feature_cols = [col for col in df.columns if col not in {"date", "units_sold"}]
    target_col = "units_sold"

    # Use chronological 80/20 split with no shuffling to respect time order
    split_index = int(len(df) * 0.8)
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    x_train, y_train = train_df[feature_cols], train_df[target_col]
    x_test, y_test = test_df[feature_cols], test_df[target_col]

    # Train Ridge regression baseline
    ridge_model = Ridge(alpha=1.0, random_state=42)
    ridge_model.fit(x_train, y_train)
    ridge_preds = ridge_model.predict(x_test)

    # Train Random Forest regressor to capture non-linear calendar/promo effects
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        random_state=42,
    )
    rf_model.fit(x_train, y_train)
    rf_preds = rf_model.predict(x_test)

    results = pd.DataFrame([
        {"Model": "Ridge Regression", **evaluate_predictions(y_test, ridge_preds)},
        {"Model": "Random Forest Regressor", **evaluate_predictions(y_test, rf_preds)},
    ])

    # Print naive reference metrics for context without altering model selection
    naive_lag1_metrics = evaluate_predictions(y_test, x_test["lag_1"].to_numpy())
    naive_lag7_metrics = evaluate_predictions(y_test, x_test["lag_7"].to_numpy())

    print(f"Train Period: {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} days)")
    print(f"Test Period:  {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} days)\n")
    print("--- Forecast Evaluation on Test Set ---")
    print(results.round(4).to_string(index=False))
    print("\n--- Reference Naive Baselines (Display Only) ---")
    print(f"Naive (lag_1):          {naive_lag1_metrics}")
    print(f"Seasonal Naive (lag_7): {naive_lag7_metrics}")


if __name__ == "__main__":
    main()

