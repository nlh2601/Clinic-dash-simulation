
# Health Policy Simulator

A ready-to-run Streamlit game where you act as a city's health commissioner. Allocate budgets, react to random events, and watch health/equity indicators evolve by ZIP code.

## Files expected

- **index_2025_predictions.csv** (required) — columns: `zip,equityscore`  
- **combined_all_zip_data.csv** (optional, recommended) — 2014–2024 with any of these if available:  
  `year, zip, diabetes, disabled, employed, health_index, high_bp, kidney_disease, bipoc, no_doctor, population`  
  Missing values/columns are handled.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

If the CSVs are in the same folder as `app.py`, they will be auto-loaded. Otherwise, upload them from the sidebar.
