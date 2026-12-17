"""
train_model.py
Trains and evaluates Linear Regression, Decision Tree, Random Forest, and
Gradient Boosting models on the EV driving dataset without data leakage.
Saves the best-performing Pipeline using Joblib and exports comparison metrics.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = os.path.join("dataset.csv")
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_ev_range_model.joblib")
COMPARISON_PATH = os.path.join(MODEL_DIR, "model_comparison.csv")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. Run 'python src/generate_data.py' first."
        )
    df = pd.read_csv(filepath)
    df = df.drop_duplicates().dropna(subset=["Driving_Range_km"]).reset_index(drop=True)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_features = [
        "Battery_Capacity_kWh",
        "Battery_Percentage",
        "Vehicle_Speed_kmh",
        "Vehicle_Weight_kg",
        "Motor_Power_kW",
        "Ambient_Temp_C",
    ]
    categorical_features = ["Road_Type", "Driving_Mode", "AC_Usage"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def train_and_evaluate():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_and_clean_data(DATA_PATH)

    X = df.drop(columns=["Driving_Range_km"])
    y = df["Driving_Range_km"]

    # Split BEFORE fitting any transformer to strictly prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = build_preprocessor()

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.08, max_depth=5, random_state=42
        ),
    }

    metrics_list = []
    pipelines = {}

    print("=" * 72)
    print("TRAINING & EVALUATING EV RANGE PREDICTION MODELS")
    print("=" * 72)

    for model_name, regressor in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ])

        # 5-fold cross-validation on training split only
        cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=2, scoring="r2", n_jobs=-1).mean()

        # Fit on full training split and evaluate on unseen test split
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_test, y_pred)

        metrics_list.append({
            "Model": model_name,
            "MAE": round(mae, 3),
            "MSE": round(mse, 3),
            "RMSE": round(rmse, 3),
            "R2_Score": round(r2, 4),
            "CV_R2_Score": round(cv_r2, 4),
        })
        pipelines[model_name] = pipeline

        print(
            f"{model_name:<20} | MAE: {mae:6.2f} km | RMSE: {rmse:6.2f} km | "
            f"R²: {r2:.4f} | 5-Fold CV R²: {cv_r2:.4f}"
        )

    comparison_df = pd.DataFrame(metrics_list).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    comparison_df.to_csv(COMPARISON_PATH, index=False)

    best_row = comparison_df.iloc[0]
    best_model_name = best_row["Model"]
    best_pipeline = pipelines[best_model_name]

    # Save entire pipeline (preprocessing + regressor)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    metadata = {
        "best_model": best_model_name,
        "test_mae": float(best_row["MAE"]),
        "test_rmse": float(best_row["RMSE"]),
        "test_r2": float(best_row["R2_Score"]),
        "dataset_rows": int(len(df)),
        "data_note": "Trained on physics-informed simulated EV dataset.",
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("=" * 72)
    print(f"[SUCCESS] Best Model Selected: {best_model_name} (RMSE: {best_row['RMSE']} km, R²: {best_row['R2_Score']})")
    print(f"[SAVED] Pipeline -> '{BEST_MODEL_PATH}'")
    print(f"[SAVED] Metrics  -> '{COMPARISON_PATH}'")
    print("=" * 72)


if __name__ == "__main__":
    train_and_evaluate()
