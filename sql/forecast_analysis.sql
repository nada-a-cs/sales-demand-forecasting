-- ============================================================================
-- Sales Demand Forecast Error & Deviation Analysis
-- Source table: sales_forecasts (loaded from outputs/sales_forecasts.csv)
-- ============================================================================

-- 1. Overall forecast accuracy summary across the 145-day test window
SELECT
    COUNT(*) AS total_forecast_days,
    ROUND(AVG(actual_units), 2) AS avg_actual_units,
    ROUND(AVG(predicted_units), 2) AS avg_predicted_units,
    ROUND(AVG(error), 2) AS mean_bias_error,
    ROUND(AVG(abs_error), 2) AS mae_units,
    ROUND(AVG(abs_error * 1.0 / NULLIF(actual_units, 0)) * 100, 2) AS mape_percent
FROM sales_forecasts;

-- 2. Categorize forecast days by absolute error severity using a CTE
WITH error_buckets AS (
    SELECT
        date,
        actual_units,
        predicted_units,
        error,
        abs_error,
        CASE
            WHEN abs_error < 10.0 THEN 'Low Error (< 10 units)'
            WHEN abs_error < 25.0 THEN 'Moderate Error (10 - 24.99 units)'
            ELSE 'High Error (>= 25 units)'
        END AS error_tier
    FROM sales_forecasts
)
SELECT
    error_tier,
    COUNT(*) AS days_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_of_days_pct,
    ROUND(AVG(abs_error), 2) AS avg_abs_error
FROM error_buckets
GROUP BY error_tier
ORDER BY avg_abs_error ASC;

-- 3. Rank top 10 highest-deviation days and track 7-day rolling MAE
SELECT
    date,
    actual_units,
    predicted_units,
    error,
    abs_error,
    ROUND(
        AVG(abs_error) OVER (
            ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_7d_mae,
    RANK() OVER (ORDER BY abs_error DESC) AS error_rank
FROM sales_forecasts
ORDER BY abs_error DESC
LIMIT 10;
