from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import typer

app = typer.Typer(
    help="""Generate a synthetic territory x month panel for device adoption.
Columns: territory_id, month, hcp_count, trials, sales, calls, webinars, digital_spend, kol_events
"""
)


@app.command()
def main(
    out: str = "data/territory_panel.parquet",
    n_territories: int = 80,
    months: int = 18,
    seed: int = 13,
) -> None:
    """Write a synthetic panel to ``out``.

    The generated data is intentionally simple but captures promotional
    features that can influence sales.
    """

    rng = np.random.default_rng(seed)
    territories = np.arange(n_territories)
    dates = pd.date_range("2023-01-01", periods=months, freq="MS")
    rows = []

    for t in territories:
        baseline = rng.uniform(0.2, 1.5)
        demand_trend = rng.normal(0.02, 0.01)
        prev_sales = 0.0

        for m, d in enumerate(dates):
            hcp = rng.integers(50, 300)
            calls = rng.integers(5, 40)
            webinars = rng.integers(0, 5)
            kol = rng.integers(0, 3)
            digital = rng.normal(2_000, 600)
            promo = 0.02 * calls + 0.15 * webinars + 0.4 * kol + 0.0002 * digital
            noise = rng.normal(0, 0.5)
            sales = max(
                0.0,
                baseline + demand_trend * m + 0.6 * promo + 0.3 * prev_sales + noise,
            )
            trials = max(0.0, sales * rng.uniform(0.7, 1.2))
            rows.append((t, d, hcp, trials, sales, calls, webinars, digital, kol))
            prev_sales = sales

    df = pd.DataFrame(
        rows,
        columns=
        [
            "territory_id",
            "month",
            "hcp_count",
            "trials",
            "sales",
            "calls",
            "webinars",
            "digital_spend",
            "kol_events",
        ],
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Wrote {out} with {len(df)} rows.")


if __name__ == "__main__":
    app()
