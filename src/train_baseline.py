from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import typer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

app = typer.Typer(help="""Train a baseline adoption model with time-aware CV.""")

FEATURES = ["hcp_count", "trials", "calls", "webinars", "digital_spend", "kol_events"]


@app.command()
def main(panel: str, out: str = "models/xgb.json") -> None:
    """Train a simple XGBoost model on the panel data."""

    df = pd.read_parquet(panel)
    df = df.sort_values(["territory_id", "month"]).reset_index(drop=True)
    df["t"] = df.groupby("territory_id").cumcount()
    X = df[FEATURES + ["t"]]
    y = df["sales"]

    tscv = TimeSeriesSplit(n_splits=4)
    maes = []
    for fold, (tr, va) in enumerate(tscv.split(X)):
        model = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[va])
        mae = mean_absolute_error(y.iloc[va], p)
        maes.append(mae)
        print(f"Fold {fold}: MAE={mae:.3f}")

    print(f"CV MAE: {np.mean(maes):.3f} ± {np.std(maes):.3f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(out)
    print(f"Saved model to {out}")


if __name__ == "__main__":
    app()
