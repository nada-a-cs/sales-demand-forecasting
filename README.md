# Sales Demand Forecasting

An end-to-end daily retail sales demand forecasting pipeline built in **VS Code** using Python (`pandas`, `numpy`, and `scikit-learn`) and SQL to generate multi-year time-series sales data, explore trend, weekly seasonality, and promotion lift, engineer non-leaky calendar/lag/rolling features, evaluate models chronologically, export test forecasts, and audit prediction errors.

## Project Structure

```text
sales-demand-forecasting/
├── data/
│   ├── raw/
│   │   └── daily_sales_demand.csv
│   └── processed/
│       └── sales_features.csv
├── scripts/
│   ├── 01_generate_sales_data.py
│   ├── 02_eda_sales.py
│   ├── 03_feature_engineering.py
│   ├── 04_train_forecast.py
│   └── 05_export_forecasts.py
│   └── 06_audit_forecasts.py
├── sql/
│   └── forecast_analysis.sql
├── outputs/
│   └── sales_forecasts.csv
├── .gitignore
├── requirements.txt
└── README.md
```

## Workflow Steps

1. **Data Generation (`scripts/01_generate_sales_data.py`):** Generates `730` consecutive daily records (`2024-01-01` to `2025-12-30`) with upward trend, weekly seasonality, annual wave, promotional lift (`promo_flag`), and `unit_price`, saving `data/raw/daily_sales_demand.csv`.
2. **Temporal EDA (`scripts/02_eda_sales.py`):** Tracks yearly demand growth (`145.69` in `2024` vs. `174.63` in `2025`), weekly patterns (higher averages on Friday–Sunday), and promotional lift (`186.09` with promo vs. `154.96` without promo).
3. **Feature Engineering (`scripts/03_feature_engineering.py`):** Builds calendar features (`day_of_week`, `month`, `is_weekend`), lag features (`lag_1`, `lag_7`), and leak-free `rolling_mean_7` using `.shift(1)` prior to `.rolling(7).mean()`, producing `723` rows across `10` columns in `data/processed/sales_features.csv`.
4. **Chronological Model Evaluation (`scripts/04_train_forecast.py`):** Uses a strict `80/20` time split (`578` train days, `145` test days) with zero shuffling and compares `Ridge` regression against `RandomForestRegressor` using `MAE`, `RMSE`, and `MAPE`.
5. **Forecast Export (`scripts/05_export_forecasts.py`):** Fits the best model (`Ridge`) on the training window and exports `actual_units`, `predicted_units`, `error`, and `abs_error` for all `145` test days to `outputs/sales_forecasts.csv`.
6. **Error Auditing (`scripts/06_audit_forecasts.py` & `sql/forecast_analysis.sql`):** Loads `outputs/sales_forecasts.csv` into an in-memory SQLite database and executes the SQL audit queries (overall accuracy, CTE error bucketing, `RANK()` deviation ranking, and 7-day rolling MAE).

## Key Results

* **Overall Mean Daily Demand:** `160.12` units (`730` days).
* **Test Evaluation (`2025-08-08` to `2025-12-30`, `145` days):**
  * **Ridge Regression:** `MAE = 12.2988`, `RMSE = 15.2735`, `MAPE = 0.0730` (`7.30%`).
  * **Random Forest Regressor:** `MAE = 13.8853`, `RMSE = 16.8140`, `MAPE = 0.0822` (`8.22%`).

## How to Run

Install the required dependencies and run the scripts sequentially from the project root in **VS Code**:

```bash
pip install -r requirements.txt
python scripts/01_generate_sales_data.py
python scripts/02_eda_sales.py
python scripts/03_feature_engineering.py
python scripts/04_train_forecast.py
python scripts/05_export_forecasts.py
python scripts/06_audit_forecasts.py
```

## Limitations & Next Steps
Synthetic single-series data; production rollouts should add TimeSeriesSplit, wrap Ridge scaling inside a Pipeline, and pair SQL error-drift checks with input-distribution monitoring and run_id metadata.