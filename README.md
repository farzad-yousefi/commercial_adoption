# Commercial Adoption & Promo Optimization (Biotech/Device)

Models early-market **adoption** and explores **promo efficiency** with elasticities & scenario planning.

## What’s here
- `data/generate_synthetic_panel.py`: synthetic territory×month panel (HCP/HCO, trials, promos, adoption)
- `src/train_baseline.py`: time-aware CV; XGBoost baseline; prints CV MAE
- `app/streamlit_main.py`: simple what-if controls (hook to model in Week 3)

## Quickstart
```bash
python data/generate_synthetic_panel.py --out data/territory_panel.parquet
python -m src.train_baseline --panel data/territory_panel.parquet --out models/xgb.json
