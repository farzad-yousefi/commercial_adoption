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

## Data Structure

The synthetic panel data is generated as a **territory-month panel** where each row represents a single territory's performance in a specific month. The dataset includes the following columns:

| Column | Description |
| --- | --- |
| `territory_id` | Unique identifier for a sales territory (integer) |
| `month` | The specific month (date, starting from 2023-01-01) |
| `hcp_count` | Number of healthcare professionals in that territory (50-300) |
| `trials` | Number of product trials (derived from sales with some variation) |
| `sales` | Sales performance (calculated based on promotional activities) |
| `calls` | Number of sales calls made (5-40) |
| `webinars` | Number of webinars conducted (0-5) |
| `digital_spend` | Digital marketing spend (normally distributed around $2,000) |
| `kol_events` | Key Opinion Leader events (0-3) |

The data generation logic creates realistic promotional relationships where sales are influenced by promotional activities (calls, webinars, KOL events, digital spend) with some persistence from previous months.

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
