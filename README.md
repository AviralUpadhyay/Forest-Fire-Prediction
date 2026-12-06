# Forest Fire Burned-Area Prediction

A supervised regression project based on the UCI Forest Fires dataset (517 records, 12 input attributes, target `area` in hectares).

## Project structure

- `main.py` — end-to-end data preparation, EDA, feature engineering, model training, evaluation and plots.
- `data/forestfires.csv` — dataset downloaded automatically on first run.
- `outputs/` — generated EDA charts, model comparison CSV and feature-importance chart.
- `models/` — saved best model pipeline and metadata.
- `requirements.txt` — Python dependencies.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

The first run downloads `forestfires.csv` from the UCI Machine Learning Repository. Internet access is required for that first download. Alternatively, manually place the official `forestfires.csv` in `data/`.

## Method

1. Keep the original four duplicate rows, matching the presentation.
2. Check missing values and target distribution.
3. Engineer `season`, `is_weekend`, `temp_x_wind` and `dry_index`.
4. One-hot encode `month`, `day`, and `season`; standardize numeric features for Linear Regression and SVR.
5. Use an 80:20 train/test split (`random_state=42`).
6. Fit Linear Regression, Decision Tree (depth 4), Random Forest (300 trees), and RBF-SVR against both raw `area` and `log1p(area)`.
7. Evaluate on the original hectare scale using MAE, RMSE and R²; estimate 5-fold CV MAE.
8. Compare with mean and median baselines and inspect Random Forest feature importance.

## Important interpretation

This is a small, highly skewed dataset. A test R² near or below zero means the models do not explain test-set variation well. Do not describe the result as a highly accurate operational early-warning system. It estimates burned area from historical observations; it does not predict whether a fire will ignite.

## Dataset citation

Cortez, P. & Morais, A. (2007). *Forest Fires* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D88D

Dataset page: https://archive.ics.uci.edu/dataset/162/forest
License: CC BY 4.0.
