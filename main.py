"""
Forest Fire Burned-Area Prediction
End-to-end implementation matching the accompanying presentation.
"""

from pathlib import Path
import urllib.request
import warnings
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
DATA_PATH = DATA_DIR / "forestfires.csv"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv"
RANDOM_STATE = 42

for folder in (DATA_DIR, OUTPUT_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load the official UCI CSV, downloading it on first run if needed."""
    if not DATA_PATH.exists():
        print("Downloading the UCI Forest Fires dataset...")
        try:
            request = urllib.request.Request(
                DATA_URL, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                DATA_PATH.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError(
                "Dataset download failed. Download forestfires.csv from the UCI "
                "Forest Fires dataset page and place it at data/forestfires.csv."
            ) from exc

    data = pd.read_csv(DATA_PATH)
    expected = {
        "X", "Y", "month", "day", "FFMC", "DMC", "DC", "ISI",
        "temp", "RH", "wind", "rain", "area"
    }
    if not expected.issubset(data.columns):
        raise ValueError(f"Unexpected dataset columns. Found: {list(data.columns)}")
    return data


def add_features(frame):
    """Create the engineered variables described in the presentation."""
    df = frame.copy()
    season_map = {
        "dec": "winter", "jan": "winter", "feb": "winter",
        "mar": "spring", "apr": "spring", "may": "spring",
        "jun": "summer", "jul": "summer", "aug": "summer",
        "sep": "autumn", "oct": "autumn", "nov": "autumn",
    }
    df["season"] = df["month"].map(season_map)
    df["is_weekend"] = df["day"].isin(["fri", "sat", "sun"]).astype(int)
    df["temp_x_wind"] = df["temp"] * df["wind"]
    df["dry_index"] = df["temp"] / (df["RH"] + 1)
    return df


def make_preprocessor(numeric_features, categorical_features, scale_numeric):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])


def model_definitions():
    return {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ), False),
        "SVR (RBF)": (SVR(kernel="rbf"), True),
    }


def make_pipeline(estimator, scale_numeric, numeric_features, categorical_features):
    prep = make_preprocessor(numeric_features, categorical_features, scale_numeric)
    return Pipeline([("preprocessor", prep), ("model", estimator)])


def predict_in_hectares(pipeline, X, target_mode):
    prediction = pipeline.predict(X)
    if target_mode == "log1p":
        prediction = np.expm1(prediction)
    # Burned area cannot be negative; clipping makes predictions physically valid.
    return np.maximum(prediction, 0)


def evaluate_cv(estimator, scale_numeric, X_train, y_train, target_mode,
                numeric_features, categorical_features):
    """5-fold CV MAE, always measured after converting predictions to hectares."""
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    for train_idx, valid_idx in kfold.split(X_train):
        X_fold_train = X_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fit = np.log1p(y_fold_train) if target_mode == "log1p" else y_fold_train

        pipe = make_pipeline(
            estimator, scale_numeric, numeric_features, categorical_features
        )
        pipe.fit(X_fold_train, y_fit)
        pred = predict_in_hectares(pipe, X_fold_valid, target_mode)
        fold_scores.append(mean_absolute_error(y_train.iloc[valid_idx], pred))
    return float(np.mean(fold_scores))


def save_eda_plots(raw, engineered):
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(raw["area"], bins=35, kde=True)
    plt.title("Distribution of Burned Area (hectares)")
    plt.xlabel("Burned area (ha)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution_raw.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(np.log1p(raw["area"]), bins=35, kde=True)
    plt.title("Distribution of log(1 + burned area)")
    plt.xlabel("log1p(area)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution_log.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    order = raw["month"].value_counts().index
    sns.countplot(data=raw, x="month", order=order)
    plt.title("Fire Incidents by Month")
    plt.xlabel("Month")
    plt.ylabel("Number of incidents")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fires_by_month.png", dpi=160)
    plt.close()

    numeric = engineered.select_dtypes(include=np.number)
    plt.figure(figsize=(12, 9))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def main():
    raw = load_data()
    print("\\n========== DATASET OVERVIEW ==========")
    print(f"Shape: {raw.shape}")
    print(f"Missing values: {int(raw.isna().sum().sum())}")
    print(f"Duplicate rows: {int(raw.duplicated().sum())} (retained)")
    print(f"Zero-area fires: {(raw['area'] == 0).sum()} / {len(raw)} "
          f"({(raw['area'] == 0).mean():.1%})")
    print(f"Maximum burned area: {raw['area'].max():.2f} ha")

    engineered = add_features(raw)
    save_eda_plots(raw, engineered)

    categorical_features = ["month", "day", "season"]
    numeric_features = [
        col for col in engineered.columns
        if col not in categorical_features + ["area"]
    ]
    X = engineered[numeric_features + categorical_features]
    y = engineered["area"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    results = []
    fitted_pipelines = {}

    for model_name, (estimator, scale_numeric) in model_definitions().items():
        for target_mode in ("raw", "log1p"):
            y_fit = np.log1p(y_train) if target_mode == "log1p" else y_train
            pipeline = make_pipeline(
                estimator, scale_numeric, numeric_features, categorical_features
            )
            pipeline.fit(X_train, y_fit)
            predictions = predict_in_hectares(pipeline, X_test, target_mode)

            row = {
                "Model": model_name,
                "Target": target_mode,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions),
                "CV_MAE": evaluate_cv(
                    estimator, scale_numeric, X_train, y_train, target_mode,
                    numeric_features, categorical_features
                ),
            }
            results.append(row)
            fitted_pipelines[(model_name, target_mode)] = pipeline
            print(f"{model_name:18s} | {target_mode:5s} | "
                  f"MAE={row['MAE']:.3f} RMSE={row['RMSE']:.3f} "
                  f"R2={row['R2']:.3f} CV-MAE={row['CV_MAE']:.3f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    mean_baseline = np.full(len(y_test), y_train.mean())
    median_baseline = np.full(len(y_test), y_train.median())
    baseline = {
        "mean_baseline_mae": float(mean_absolute_error(y_test, mean_baseline)),
        "median_baseline_mae": float(mean_absolute_error(y_test, median_baseline)),
    }
    print("\\nBaseline MAE:", baseline)

    best_row = results_df.loc[results_df["MAE"].idxmin()]
    best_key = (best_row["Model"], best_row["Target"])
    best_pipeline = fitted_pipelines[best_key]
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    metadata = {
        "best_model": str(best_row["Model"]),
        "target_transform": str(best_row["Target"]),
        "test_metrics": {
            "MAE": float(best_row["MAE"]),
            "RMSE": float(best_row["RMSE"]),
            "R2": float(best_row["R2"]),
            "CV_MAE": float(best_row["CV_MAE"]),
        },
        "baseline": baseline,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "random_state": RANDOM_STATE,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Random Forest feature importance for the raw-target model.
    rf = fitted_pipelines[("Random Forest", "raw")]
    feature_names = rf.named_steps["preprocessor"].get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(9, 6))
    sns.barplot(data=importance_df.head(12), x="importance", y="feature")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "random_forest_feature_importance.png", dpi=160)
    plt.close()

    print("\\n========== MODEL SELECTION ==========")
    print(results_df.sort_values("MAE").to_string(index=False))
    print(f"Best test MAE: {best_row['MAE']:.3f} ha "
          f"({best_row['Model']}, {best_row['Target']})")
    print("\\nFiles saved in outputs/ and models/")
    print("Note: model results can differ slightly from slide values if the "
          "original notebook used a different random seed or preprocessing order.")


if __name__ == "__main__":
    main()
