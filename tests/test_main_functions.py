import sys
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

# Ensure project root is on the path so ``data`` and ``src`` are importable
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.generate_synthetic_panel import app as generate_app
from src.train_baseline import app as train_app


def test_generate_panel_main(tmp_path):
    out = tmp_path / "panel.parquet"
    runner = CliRunner()
    result = runner.invoke(
        generate_app,
        [
            "--out",
            str(out),
            "--n-territories",
            "3",
            "--months",
            "2",
            "--seed",
            "0",
        ],
    )
    assert result.exit_code == 0

    assert out.exists()
    df = pd.read_parquet(out)
    assert len(df) == 3 * 2
    expected_cols = {
        "territory_id",
        "month",
        "hcp_count",
        "trials",
        "sales",
        "calls",
        "webinars",
        "digital_spend",
        "kol_events",
    }
    assert expected_cols.issubset(df.columns)


def test_train_baseline_main(tmp_path):
    panel_path = tmp_path / "panel.parquet"
    runner = CliRunner()
    # First generate the panel via CLI
    gen_result = runner.invoke(
        generate_app,
        [
            "--out",
            str(panel_path),
            "--n-territories",
            "3",
            "--months",
            "5",
            "--seed",
            "0",
        ],
    )
    assert gen_result.exit_code == 0

    model_path = tmp_path / "model.json"
    train_result = runner.invoke(
        train_app,
        [str(panel_path), "--out", str(model_path)],
    )
    assert train_result.exit_code == 0

    assert model_path.exists()
