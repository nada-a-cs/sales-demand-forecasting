"""Load exported forecasts into SQLite and execute SQL error-audit queries."""

from pathlib import Path
import sqlite3
import pandas as pd

def main() -> None:
    """Run forecast_analysis.sql against outputs/sales_forecasts.csv."""
    csv_path = Path("outputs/sales_forecasts.csv")
    sql_path = Path("sql/forecast_analysis.sql")

    if not csv_path.exists():
        raise FileNotFoundError("Missing outputs/sales_forecasts.csv. Run 05_export_forecasts.py first.")

    df_forecasts = pd.read_csv(csv_path)
    sql_script = sql_path.read_text(encoding="utf-8")

   # Split statements cleanly while ignoring standalone comment blocks
    statements = [
        stmt.strip()
        for stmt in sql_script.split(";")
        if any(line.strip() and not line.strip().startswith("--") for line in stmt.splitlines())
    ]

    with sqlite3.connect(":memory:") as conn:
        df_forecasts.to_sql("sales_forecasts", conn, index=False)

        for idx, query in enumerate(statements, start=1):
            result = pd.read_sql_query(query, conn)
            print(f"\n--- Audit Query {idx} ---")
            print(result.to_string(index=False))


if __name__ == "__main__":
    main()