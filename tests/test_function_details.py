import sys
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

# Ensure project root is on path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.generate_synthetic_panel import main as generate_main
from src.train_baseline import main as train_main


def test_generate_panel_deterministic(tmp_path):
    out = tmp_path / "panel.parquet"
    generate_main(out=str(out), n_territories=2, months=2, seed=1)
    df = pd.read_parquet(out)
    assert df.shape == (4, 9)
    first = df.iloc[0]
    assert first["hcp_count"] == 58
    assert first["calls"] == 10
    assert first["webinars"] == 4
    assert first["kol_events"] == 2
    assert abs(first["digital_spend"] - 2543.213520) < 1e-6
    assert abs(first["sales"] - 2.353741) < 1e-6


def test_train_baseline_predict(tmp_path):
    panel = tmp_path / "panel.parquet"
    generate_main(out=str(panel), n_territories=3, months=6, seed=0)
    model_path = tmp_path / "model.json"
    train_main(panel=str(panel), out=str(model_path))
    assert model_path.exists()
    model = XGBRegressor()
    model.load_model(str(model_path))
    df = pd.read_parquet(panel)
    df = df.sort_values(["territory_id", "month"]).reset_index(drop=True)
    df["t"] = df.groupby("territory_id").cumcount()
    X = df[["hcp_count", "trials", "calls", "webinars", "digital_spend", "kol_events", "t"]]
    preds = model.predict(X.head(2))
    assert preds.shape == (2,)
