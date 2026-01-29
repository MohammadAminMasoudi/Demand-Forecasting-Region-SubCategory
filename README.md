[README.md](https://github.com/user-attachments/files/24949585/README.md)
# Demand Forecasting (Region × Product Sub-Category)

This project forecasts **daily demand** aggregated at **Region × Product_Sub_Category** and compares:

- naive  
- seasonal_naive  
- hw_add (Holt–Winters additive)  
- arima  
- sarima  
- prophet  
- moving_avg  
- lgb (LightGBM)  

It also computes **FA / FB** using a **time-wise → subcategory-wise → national** aggregation (the most granular time-based approach).

## Data
Expected input is an Excel file with (at least) these columns:

- `Region`
- `Product_Sub_Category`
- `BillingDate`
- `BillingNetQuantity`

Run:
```bash
python run.py --data Sales_Dist6_Tehran.xlsx --horizon 14 --output_dir outputs
```

## Outputs
In `--output_dir`:

- `forecasts_long.csv` (actual + all model forecasts)
- `metrics_final_fa_fb.csv` (final FA/FB per model)
- `forecast_plots_all_models.pdf` (one page per Region×SubCategory)

## Notes
- Missing dates are filled with 0 demand (full daily calendar per series).
- Outlier capping uses **train-only** IQR bounds and is applied only up to validation end (to avoid leakage).
- LightGBM forecasts are generated recursively for the test horizon.
