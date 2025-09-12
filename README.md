# Commercial Adoption & Promo Optimization (Biotech/Device)

This repository explores early market adoption and promotional efficiency for biotech or device launches. It includes synthetic data generation, a baseline machine‑learning model, and a lightweight Streamlit UI for scenario planning.

## Project structure

| Path | Description |
| --- | --- |
| `data/generate_synthetic_panel.py` | Typer CLI that builds a territory×month panel with HCP counts, promo activity, trials, and sales. |
| `src/train_baseline.py` | Trains an XGBoost regressor with time‑aware cross‑validation to model sales from promo inputs. |
| `app/streamlit_main.py` | Prototype Streamlit dashboard with sliders for what‑if promo scenarios. |
| `tests/` | Placeholder tests executed with `pytest`. |
| `requirements.txt` | Python dependencies. |
| `Makefile` | Helper targets for setup, formatting, linting, and testing. |

## Quick start

1. **Install dependencies**

   ```bash
   make setup  # creates .venv and installs requirements
   ```

2. **Train the baseline model**

   Uses the included 20-row sample panel.

   ```bash
   python -m src.train_baseline --panel data/sample_panel.parquet --out models/xgb.json
   ```

3. **(Optional) Generate a larger synthetic panel**

   ```bash
   python data/generate_synthetic_panel.py --out data/territory_panel.parquet
   ```

4. **Launch the Streamlit prototype**

   ```bash
   streamlit run app/streamlit_main.py
   ```

## Development

- `make fmt` – run Ruff import sorting and Black formatting.
- `make lint` – run static analysis with Ruff.
- `make test` – execute the test suite with Pytest.

## License

Distributed under the MIT License. See `LICENSE` for details.
