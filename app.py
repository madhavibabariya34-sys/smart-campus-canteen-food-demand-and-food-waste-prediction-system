"""
Smart Campus Canteen – Food Demand & Food Waste Prediction System
=================================================================
A complete B.Tech Computer Engineering academic project implementing:
  1. Data loading & integrity auditing (clearly labelled synthetic dataset)
  2. Data preprocessing & missing-value handling (zero data leakage)
  3. Feature engineering & statistical feature selection (f_regression + RF importance)
  4. Machine Learning models: Linear Regression & Random Forest Regressor
  5. Evaluation metrics: MAE, RMSE, R², and 5-fold Cross-Validation
  6. Interactive food demand prediction & food wastage risk estimation
  7. Responsive, publication-grade Streamlit analytics dashboard

Run command:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. PROJECT CONFIGURATION & CONSTANTS
# ---------------------------------------------------------------------------

APP_TITLE = "Smart Campus Canteen"
APP_SUBTITLE = "Food Demand & Food Waste Prediction System"
DATASET_FILENAME = "campus_canteen_dataset.csv"
DATASET_PATH = Path(__file__).resolve().parent / DATASET_FILENAME
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Explicit ordering for calendar visuals
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEATHER_ORDER = ["Sunny", "Hot", "Cloudy", "Rainy", "Cold"]
OCCASION_ORDER = ["Regular Day", "Exam Week", "Campus Event", "Festival", "Holiday"]

# Columns excluded from training to prevent target leakage:
# 'Actual Sales', 'Food Wastage', and 'Quantity Prepared' occur after or
# simultaneously with daily demand and therefore MUST NOT be used as features.
LEAKAGE_COLUMNS = ["Quantity Prepared", "Actual Sales", "Food Wastage"]

TARGET_COLUMN = "Food Demand"
NUMERIC_FEATURES = ["Student Attendance", "Previous Sales", "Day_Num", "Month", "Is_Weekend"]
CATEGORICAL_FEATURES = ["Day", "Weather", "Food Item", "Festival or Holiday"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Eco-campus color palette
PRIMARY = "#0F766E"      # Deep teal
PRIMARY_LIGHT = "#14B8A6"
SECONDARY = "#1E3A5F"    # Academic navy
ACCENT = "#D97706"       # Warm amber
DANGER = "#DC2626"       # Alert crimson
SUCCESS = "#15803D"      # Forest green
SLATE = "#475569"
BG_SOFT = "#F1F5F9"

sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFCFB",
    "axes.edgecolor": "#CBD5E1",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
})


# ---------------------------------------------------------------------------
# 2. DATA STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class ModelResult:
    """Stores trained pipeline, test metrics, cross-validation scores, and predictions."""
    name: str
    pipeline: Pipeline
    mae: float
    rmse: float
    r2: float
    cv_r2_mean: float
    cv_r2_std: float
    cv_mae_mean: float
    y_test: pd.Series
    y_pred: np.ndarray
    residuals: np.ndarray


@dataclass
class PreprocessingReport:
    """Auditable summary of dataset shape, missing values, and feature selection."""
    raw_rows: int
    raw_cols: int
    clean_rows: int
    duplicates_removed: int
    missing_before: Dict[str, int]
    missing_after: int
    imputation_strategies: Dict[str, str]
    numeric_features: List[str]
    categorical_features: List[str]
    excluded_leakage_cols: List[str]
    date_start: str
    date_end: str


# ---------------------------------------------------------------------------
# 3. DATA LOADING & PREPROCESSING
# ---------------------------------------------------------------------------

def load_dataset(csv_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the canteen CSV dataset from the exact project path."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{csv_path}'. "
            f"Please ensure '{DATASET_FILENAME}' is in the same directory as app.py."
        )
    df = pd.read_csv(csv_path)
    return df


def engineer_and_audit(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """
    Perform data cleaning, missing-value auditing, and calendar feature engineering.

    Note: Imputation for ML modeling itself is fit strictly inside the scikit-learn
    Pipeline on the training split to prevent train/test data leakage. For visual
    analytics and exploration, we create a cleanly imputed copy as well.
    """
    df = raw_df.copy()
    raw_rows, raw_cols = df.shape

    # Track duplicates
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Parse dates cleanly
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", TARGET_COLUMN]).reset_index(drop=True)

    # Derive calendar features strictly known BEFORE demand occurs
    df["Day_Num"] = df["Date"].dt.dayofweek          # 0=Monday .. 6=Sunday
    df["Month"] = df["Date"].dt.month                # 1..12
    df["Is_Weekend"] = (df["Day_Num"] >= 5).astype(int)

    # Audit missing values across raw dataset columns
    missing_series = raw_df.isna().sum()
    missing_before = {col: int(val) for col, val in missing_series.items() if val > 0}

    # Build clean copy for EDA charts & preview statistics (ML uses train-only imputers)
    imputation_strategies: Dict[str, str] = {}
    for col in df.columns:
        if df[col].isna().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                median_val = float(df[col].median())
                df[col] = df[col].fillna(median_val)
                imputation_strategies[col] = f"Median ({median_val:.1f}) [fit on train split for ML]"
            else:
                mode_val = str(df[col].mode().iloc[0])
                df[col] = df[col].fillna(mode_val)
                imputation_strategies[col] = f"Mode ('{mode_val}') [fit on train split for ML]"

    report = PreprocessingReport(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        clean_rows=len(df),
        duplicates_removed=dup_count,
        missing_before=missing_before,
        missing_after=int(df.isna().sum().sum()),
        imputation_strategies=imputation_strategies,
        numeric_features=NUMERIC_FEATURES.copy(),
        categorical_features=CATEGORICAL_FEATURES.copy(),
        excluded_leakage_cols=LEAKAGE_COLUMNS.copy(),
        date_start=df["Date"].min().strftime("%Y-%m-%d"),
        date_end=df["Date"].max().strftime("%Y-%m-%d"),
    )
    return df, report


def prepare_ml_matrix(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare raw (un-imputed) feature matrix X and target y for leak-free Pipeline training.
    Only calendar feature engineering is performed here; imputation, scaling, and encoding
    are fitted solely inside the training fold.
    """
    df = raw_df.drop_duplicates().copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", TARGET_COLUMN]).reset_index(drop=True)

    df["Day_Num"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["Is_Weekend"] = (df["Day_Num"] >= 5).astype(int)

    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(float).copy()
    return X, y


# ---------------------------------------------------------------------------
# 4. PIPELINE CONSTRUCTION, TRAINING & EVALUATION
# ---------------------------------------------------------------------------

def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with train-only imputation & encoding."""
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def train_and_evaluate(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train Linear Regression and Random Forest Regressor models, compute test
    metrics (MAE, RMSE, R²), 5-fold cross-validation metrics, and feature importances.
    """
    X, y = prepare_ml_matrix(raw_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    models_config = {
        "Linear Regression": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("regressor", LinearRegression()),
        ]),
        "Random Forest Regressor": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("regressor", RandomForestRegressor(
                n_estimators=220,
                max_depth=16,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: Dict[str, ModelResult] = {}

    for name, pipeline in models_config.items():
        # Fit on training split
        pipeline.fit(X_train, y_train)

        # Predict on held-out test split
        y_pred = np.clip(pipeline.predict(X_test), 0, None)

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))

        # 5-fold cross-validation across full dataset
        cv_r2 = cross_val_score(pipeline, X, y, cv=kf, scoring="r2")
        cv_mae = -cross_val_score(pipeline, X, y, cv=kf, scoring="neg_mean_absolute_error")

        results[name] = ModelResult(
            name=name,
            pipeline=pipeline,
            mae=mae,
            rmse=rmse,
            r2=r2,
            cv_r2_mean=float(cv_r2.mean()),
            cv_r2_std=float(cv_r2.std()),
            cv_mae_mean=float(cv_mae.mean()),
            y_test=y_test.reset_index(drop=True),
            y_pred=y_pred,
            residuals=y_test.to_numpy() - y_pred,
        )

    # Identify best model by highest test R² (tie-break by lowest MAE)
    best_model_name = max(
        results.keys(),
        key=lambda k: (results[k].r2, -results[k].mae),
    )

    # Feature selection analysis (F-regression score + Random Forest importances)
    rf_pipeline = results["Random Forest Regressor"].pipeline
    rf_pre = rf_pipeline.named_steps["preprocessor"]
    rf_reg = rf_pipeline.named_steps["regressor"]
    feature_names = rf_pre.get_feature_names_out()
    clean_feature_names = [
        fn.replace("num__", "").replace("cat__", "") for fn in feature_names
    ]

    rf_imp_df = pd.DataFrame({
        "Feature": clean_feature_names,
        "RF_Importance": rf_reg.feature_importances_,
    })

    # Compute univariate F-statistic on encoded training matrix
    X_train_enc = rf_pre.transform(X_train)
    f_vals, p_vals = f_regression(X_train_enc, y_train)
    f_vals = np.nan_to_num(f_vals, nan=0.0)
    rf_imp_df["F_Score"] = f_vals
    rf_imp_df["P_Value"] = np.nan_to_num(p_vals, nan=1.0)
    rf_imp_df = rf_imp_df.sort_values("RF_Importance", ascending=False).reset_index(drop=True)

    # Grouped importance by original input feature (easier to interpret academically)
    def map_to_group(encoded_name: str) -> str:
        for col in MODEL_FEATURES:
            if encoded_name == col or encoded_name.startswith(f"{col}_"):
                return col
        return encoded_name

    rf_imp_df["Original_Feature"] = rf_imp_df["Feature"].map(map_to_group)
    grouped_imp_df = (
        rf_imp_df.groupby("Original_Feature", as_index=False)["RF_Importance"]
        .sum()
        .sort_values("RF_Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "results": results,
        "best_model_name": best_model_name,
        "feature_importance_detail": rf_imp_df,
        "feature_importance_grouped": grouped_imp_df,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_context": X_test.reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# 5. PREDICTION & FOOD WASTAGE RISK ESTIMATION
# ---------------------------------------------------------------------------

def make_single_input(
    day: str,
    month: int,
    weather: str,
    attendance: int,
    previous_sales: int,
    food_item: str,
    occasion: str,
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the exact pipeline feature schema."""
    day_num = DAY_ORDER.index(day)
    is_weekend = 1 if day_num >= 5 else 0
    return pd.DataFrame([{
        "Student Attendance": float(attendance),
        "Previous Sales": float(previous_sales),
        "Day_Num": int(day_num),
        "Month": int(month),
        "Is_Weekend": int(is_weekend),
        "Day": day,
        "Weather": weather,
        "Food Item": food_item,
        "Festival or Holiday": occasion,
    }])


def estimate_wastage_risk(
    predicted_demand: float,
    planned_quantity: float,
    model_rmse: float,
) -> Dict[str, Any]:
    """
    Estimate surplus/wastage or stockout risk from predicted demand and planned preparation.

    Risk tiers (based on planned surplus % relative to planned quantity):
      - Stockout Risk : Planned < Predicted Demand - 0.5 * RMSE
      - Low Risk      : Surplus <= 8% of planned quantity
      - Moderate Risk : 8% < Surplus <= 18% of planned quantity
      - High Risk     : Surplus > 18% of planned quantity
    """
    pred = max(1.0, float(predicted_demand))
    planned = max(1.0, float(planned_quantity))
    surplus = planned - pred
    surplus_pct = (surplus / planned) * 100.0
    recommended_qty = int(round(pred + 0.35 * model_rmse))  # Small safety margin

    if surplus < -0.5 * model_rmse:
        shortage = int(round(abs(surplus)))
        return {
            "level": "Stockout Risk",
            "badge_color": "#0284C7",
            "bg_color": "#E0F2FE",
            "surplus_units": int(round(surplus)),
            "wastage_pct": 0.0,
            "recommended_qty": recommended_qty,
            "summary": f"Likely under-preparation of ~{shortage} units below expected demand.",
            "action": f"Consider increasing preparation to ~{recommended_qty} units to prevent stockouts during peak hours.",
        }
    if surplus_pct <= 8.0:
        return {
            "level": "Low Risk",
            "badge_color": SUCCESS,
            "bg_color": "#DCFCE7",
            "surplus_units": max(0, int(round(surplus))),
            "wastage_pct": max(0.0, surplus_pct),
            "recommended_qty": recommended_qty,
            "summary": "Planned quantity closely aligns with predicted demand.",
            "action": "Optimal preparation level. Maintain batch cooking for peak service windows.",
        }
    if surplus_pct <= 18.0:
        return {
            "level": "Moderate Risk",
            "badge_color": ACCENT,
            "bg_color": "#FEF3C7",
            "surplus_units": int(round(surplus)),
            "wastage_pct": surplus_pct,
            "recommended_qty": recommended_qty,
            "summary": f"Potential surplus of ~{int(round(surplus))} units ({surplus_pct:.1f}% of planned prep).",
            "action": f"Trim preparation closer to ~{recommended_qty} units or hold back the last batch until mid-service.",
        }
    return {
        "level": "High Risk",
        "badge_color": DANGER,
        "bg_color": "#FEE2E2",
        "surplus_units": int(round(surplus)),
        "wastage_pct": surplus_pct,
        "recommended_qty": recommended_qty,
        "summary": f"High over-preparation risk: ~{int(round(surplus))} excess units ({surplus_pct:.1f}% wastage).",
        "action": f"Reduce planned preparation by ~{max(0, int(round(planned - recommended_qty)))} units to cut food waste.",
    }


# ---------------------------------------------------------------------------
# 6. REUSABLE MATPLOTLIB / SEABORN CHART BUILDERS
# ---------------------------------------------------------------------------

def plot_demand_vs_sales_trend(df: pd.DataFrame) -> plt.Figure:
    """Weekly aggregated Demand vs Actual Sales vs Food Wastage line chart."""
    daily = (
        df.groupby("Date", as_index=False)[["Food Demand", "Actual Sales", "Food Wastage"]]
        .sum()
        .sort_values("Date")
    )
    weekly = daily.set_index("Date").resample("W").mean().reset_index()

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(weekly["Date"], weekly["Food Demand"], color=PRIMARY, lw=2.3, marker="o", ms=3.5, label="Avg Daily Demand")
    ax.plot(weekly["Date"], weekly["Actual Sales"], color=SECONDARY, lw=2.0, linestyle="--", label="Avg Actual Sales")
    ax.fill_between(weekly["Date"], weekly["Food Wastage"], color=DANGER, alpha=0.20, label="Avg Daily Wastage")
    ax.plot(weekly["Date"], weekly["Food Wastage"], color=DANGER, lw=1.4)

    ax.set_title("Weekly Trend: Campus Canteen Demand, Actual Sales & Food Wastage")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units / Plates per Day")
    ax.legend(frameon=True, facecolor="white", ncol=3, loc="upper right", fontsize=8.5)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig


def plot_item_demand_wastage(df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart of average Demand, Actual Sales, and Wastage by Food Item."""
    summary = (
        df.groupby("Food Item", as_index=False)[["Food Demand", "Actual Sales", "Food Wastage"]]
        .mean()
        .sort_values("Food Demand", ascending=False)
    )
    x = np.arange(len(summary))
    width = 0.27

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    b1 = ax.bar(x - width, summary["Food Demand"], width, label="Avg Demand", color=PRIMARY)
    b2 = ax.bar(x, summary["Actual Sales"], width, label="Avg Actual Sales", color=SECONDARY)
    b3 = ax.bar(x + width, summary["Food Wastage"], width, label="Avg Wastage", color=DANGER)

    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(summary["Food Item"], rotation=15, ha="right")
    ax.set_ylabel("Average Units per Day")
    ax.set_title("Average Daily Demand, Sales & Wastage by Food Item")
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(res_lr: ModelResult, res_rf: ModelResult) -> plt.Figure:
    """Side-by-side Actual vs Predicted scatter plots for both regression models."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True, sharey=True)
    y_min = min(float(res_lr.y_test.min()), float(res_rf.y_test.min()))
    y_max = max(float(res_lr.y_test.max()), float(res_rf.y_test.max()))

    for ax, res, color in zip(
        axes,
        (res_lr, res_rf),
        (SECONDARY, PRIMARY),
    ):
        ax.scatter(res.y_test, res.y_pred, alpha=0.52, s=26, color=color, edgecolors="white", linewidth=0.4)
        ax.plot([y_min, y_max], [y_min, y_max], color=DANGER, linestyle="--", lw=1.6, label="Ideal Fit (y = x)")
        ax.set_title(f"{res.name}\nR² = {res.r2:.3f} | MAE = {res.mae:.2f} | RMSE = {res.rmse:.2f}", fontsize=10.5)
        ax.set_xlabel("Actual Food Demand (units)")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    axes[0].set_ylabel("Predicted Food Demand (units)")
    fig.suptitle("Actual vs Predicted Food Demand (Test Set)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_model_comparison_bars(res_lr: ModelResult, res_rf: ModelResult) -> plt.Figure:
    """Compare MAE, RMSE, and R² between Linear Regression and Random Forest."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # Error metrics (lower is better)
    metrics_err = ["MAE", "RMSE", "CV MAE (5-fold)"]
    lr_err = [res_lr.mae, res_lr.rmse, res_lr.cv_mae_mean]
    rf_err = [res_rf.mae, res_rf.rmse, res_rf.cv_mae_mean]
    x = np.arange(len(metrics_err))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, lr_err, w, label="Linear Regression", color=SECONDARY)
    b2 = axes[0].bar(x + w / 2, rf_err, w, label="Random Forest", color=PRIMARY)
    axes[0].bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
    axes[0].bar_label(b2, fmt="%.2f", padding=2, fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_err)
    axes[0].set_ylabel("Error (units) — Lower is Better")
    axes[0].set_title("Error Metric Comparison")
    axes[0].legend(fontsize=8, frameon=True, facecolor="white")

    # R² metrics (higher is better)
    metrics_r2 = ["Test R²", "CV R² (5-fold)"]
    lr_r2 = [res_lr.r2, res_lr.cv_r2_mean]
    rf_r2 = [res_rf.r2, res_rf.cv_r2_mean]
    x2 = np.arange(len(metrics_r2))

    b3 = axes[1].bar(x2 - w / 2, lr_r2, w, label="Linear Regression", color=SECONDARY)
    b4 = axes[1].bar(x2 + w / 2, rf_r2, w, label="Random Forest", color=PRIMARY)
    axes[1].bar_label(b3, fmt="%.3f", padding=2, fontsize=8)
    axes[1].bar_label(b4, fmt="%.3f", padding=2, fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_r2)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("R² Score — Higher is Better")
    axes[1].set_title("Goodness of Fit (R²) Comparison")
    axes[1].legend(fontsize=8, frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    return fig


def plot_residuals(res_lr: ModelResult, res_rf: ModelResult) -> plt.Figure:
    """Residual error histogram comparison."""
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    sns.histplot(res_lr.residuals, kde=True, color=SECONDARY, alpha=0.35, label="Linear Regression", ax=ax, bins=28)
    sns.histplot(res_rf.residuals, kde=True, color=PRIMARY, alpha=0.45, label="Random Forest", ax=ax, bins=28)
    ax.axvline(0, color=DANGER, linestyle="--", lw=1.4, label="Zero Error")
    ax.set_title("Residual Error Distribution (Actual − Predicted)")
    ax.set_xlabel("Prediction Error (units)")
    ax.set_ylabel("Frequency")
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_feature_importance(grouped_imp_df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart showing grouped Random Forest feature importance."""
    plot_df = grouped_imp_df.sort_values("RF_Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.1))
    bars = ax.barh(plot_df["Original_Feature"], plot_df["RF_Importance"] * 100, color=PRIMARY)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title("Feature Importance by Input Factor (Random Forest Regressor)")
    ax.set_xlim(0, max(plot_df["RF_Importance"].max() * 118, 10))
    fig.tight_layout()
    return fig


def plot_heatmap_item_day(df: pd.DataFrame) -> plt.Figure:
    """Heatmap of mean food demand across Food Items and Days of the Week."""
    pivot = df.pivot_table(index="Food Item", columns="Day", values="Food Demand", aggfunc="mean")
    existing_days = [d for d in DAY_ORDER if d in pivot.columns]
    pivot = pivot[existing_days]

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", linewidths=0.5, ax=ax, cbar_kws={"label": "Avg Demand"})
    ax.set_title("Average Food Demand Heatmap: Food Item × Day of Week")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def plot_weather_boxplot(df: pd.DataFrame) -> plt.Figure:
    """Boxplot comparing food demand distribution across weather conditions."""
    existing_weather = [w for w in WEATHER_ORDER if w in df["Weather"].unique()]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    sns.boxplot(
        data=df, x="Weather", y="Food Demand", order=existing_weather,
        hue="Weather", palette="Set2", legend=False, ax=ax,
    )
    ax.set_title("Food Demand Distribution by Weather Condition")
    ax.set_xlabel("Weather")
    ax.set_ylabel("Food Demand (units)")
    fig.tight_layout()
    return fig


def plot_attendance_scatter(df: pd.DataFrame) -> plt.Figure:
    """Scatter plot with regression line: Student Attendance vs Food Demand."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    sns.scatterplot(
        data=df, x="Student Attendance", y="Food Demand",
        hue="Festival or Holiday", alpha=0.65, s=28, palette="viridis", ax=ax,
    )
    sns.regplot(
        data=df, x="Student Attendance", y="Food Demand",
        scatter=False, color=DANGER, line_kws={"lw": 2, "ls": "--"}, ax=ax,
    )
    ax.set_title("Student Attendance vs Food Demand")
    ax.set_xlabel("Student Attendance (students on campus)")
    ax.set_ylabel("Food Demand (units)")
    ax.legend(title="Occasion", fontsize=7.5, title_fontsize=8, loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def plot_occasion_bar(df: pd.DataFrame) -> plt.Figure:
    """Bar chart of average Food Demand and Food Wastage by Occasion."""
    existing = [o for o in OCCASION_ORDER if o in df["Festival or Holiday"].unique()]
    summary = (
        df.groupby("Festival or Holiday", as_index=False)[["Food Demand", "Food Wastage"]]
        .mean()
    )
    summary["order"] = summary["Festival or Holiday"].map(lambda v: existing.index(v) if v in existing else 99)
    summary = summary.sort_values("order")

    x = np.arange(len(summary))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    b1 = ax.bar(x - w / 2, summary["Food Demand"], w, label="Avg Food Demand", color=PRIMARY)
    b2 = ax.bar(x + w / 2, summary["Food Wastage"], w, label="Avg Food Wastage", color=DANGER)
    ax.bar_label(b1, fmt="%.0f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["Festival or Holiday"], rotation=12, ha="right")
    ax.set_ylabel("Units per Item / Day")
    ax.set_title("Impact of Campus Occasions & Holidays on Demand and Wastage")
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. STREAMLIT DASHBOARD UI
# ---------------------------------------------------------------------------

def _inject_custom_css(st) -> None:
    """Apply clean, modern college-project styling."""
    st.markdown(
        f"""
        <style>
            .block-container {{
                padding-top: 1.4rem;
                padding-bottom: 2.2rem;
                max-width: 1280px;
            }}
            .hero-card {{
                background: linear-gradient(125deg, #0F766E 0%, #1E3A5F 100%);
                color: #FFFFFF;
                padding: 1.45rem 1.8rem;
                border-radius: 14px;
                margin-bottom: 1.2rem;
                box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
            }}
            .hero-title {{
                font-size: 1.85rem;
                font-weight: 800;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.02em;
                color: #FFFFFF;
            }}
            .hero-subtitle {{
                font-size: 1.02rem;
                color: #CCFBF1;
                margin: 0 0 0.65rem 0;
            }}
            .synthetic-badge {{
                display: inline-block;
                background: rgba(255, 255, 255, 0.16);
                border: 1px solid rgba(255, 255, 255, 0.35);
                color: #F0FDFA;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.22rem 0.68rem;
                border-radius: 999px;
            }}
            .kpi-card {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid {PRIMARY};
                border-radius: 12px;
                padding: 0.95rem 1.1rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                height: 100%;
            }}
            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 700;
                color: #64748B;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.3rem;
            }}
            .kpi-value {{
                font-size: 1.65rem;
                font-weight: 800;
                color: #0F172A;
                line-height: 1.15;
            }}
            .kpi-sub {{
                font-size: 0.78rem;
                color: #475569;
                margin-top: 0.25rem;
            }}
            .risk-card {{
                border-radius: 12px;
                padding: 1.1rem 1.25rem;
                border: 1px solid rgba(15, 23, 42, 0.1);
                margin-top: 0.6rem;
            }}
            .section-note {{
                background: #F8FAFC;
                border-left: 4px solid {PRIMARY};
                padding: 0.7rem 0.95rem;
                border-radius: 0 8px 8px 0;
                font-size: 0.88rem;
                color: #334155;
                margin-bottom: 0.9rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(st, label: str, value: str, sub: str, border_color: str = PRIMARY) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(st, report: PreprocessingReport) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🍽️ {APP_TITLE} — {APP_SUBTITLE}</div>
            <div class="hero-subtitle">
                Machine Learning dashboard using Linear Regression &amp; Random Forest Regressor
                to forecast daily meal demand and minimize campus food wastage.
            </div>
            <span class="synthetic-badge">
                ⚠️ Simulated Synthetic Dataset ({report.raw_rows:,} records · {report.date_start} to {report.date_end}) — Not real-world collected data
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard() -> None:
    """Main Streamlit UI entry point."""
    import streamlit as st

    st.set_page_config(
        page_title=f"{APP_TITLE} | {APP_SUBTITLE}",
        page_icon="🍽️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css(st)

    @st.cache_data(show_spinner=False)
    def cached_pipeline():
        raw_df = load_dataset(DATASET_PATH)
        clean_df, report = engineer_and_audit(raw_df)
        training = train_and_evaluate(raw_df)
        return raw_df, clean_df, report, training

    try:
        raw_df, clean_df, report, training = cached_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    results: Dict[str, ModelResult] = training["results"]
    best_name: str = training["best_model_name"]
    best_res: ModelResult = results[best_name]
    res_lr: ModelResult = results["Linear Regression"]
    res_rf: ModelResult = results["Random Forest Regressor"]

    # Sidebar navigation
    with st.sidebar:
        st.markdown(f"### 🍽️ {APP_TITLE}")
        st.caption("B.Tech Computer Engineering ML Project")
        st.divider()

        page = st.radio(
            "Navigate Dashboard",
            [
                "📊 Dashboard Overview",
                "🔮 Demand Prediction",
                "⚖️ Model Comparison",
                "📈 Sales & Demand Analytics",
                "🗂️ Dataset Explorer",
            ],
            index=0,
        )

        st.divider()
        st.markdown("#### Model Snapshot")
        st.metric("Best Model", "Random Forest" if "Random Forest" in best_name else "Linear Reg.")
        st.metric("Test R² Score", f"{best_res.r2:.3f}")
        st.metric("Test MAE", f"{best_res.mae:.2f} units")
        st.divider()
        st.caption(
            "**Dataset File:** `campus_canteen_dataset.csv`\n\n"
            "**Notice:** This academic project uses a clearly labelled synthetic dataset "
            "generated to model realistic Indian campus canteen behavior."
        )

    _render_hero(st, report)

    # ------------------------------------------------------------------
    # PAGE 1: DASHBOARD OVERVIEW
    # ------------------------------------------------------------------
    if page == "📊 Dashboard Overview":
        total_demand = int(clean_df["Food Demand"].sum())
        total_wastage = int(clean_df["Food Wastage"].sum())
        avg_daily_waste_pct = (
            clean_df["Food Wastage"].sum() / max(1, clean_df["Quantity Prepared"].sum())
        ) * 100.0
        avg_attendance = int(round(clean_df.groupby("Date")["Student Attendance"].mean().mean()))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_kpi_card(st, "Dataset Records", f"{len(clean_df):,}", f"{clean_df['Food Item'].nunique()} items · {clean_df['Date'].nunique()} days", PRIMARY)
        with c2:
            _render_kpi_card(st, "Total Food Demand", f"{total_demand:,}", f"Avg campus attendance: {avg_attendance}/day", SECONDARY)
        with c3:
            _render_kpi_card(st, "Avg Wastage Rate", f"{avg_daily_waste_pct:.1f}%", f"{total_wastage:,} total wasted units", DANGER)
        with c4:
            _render_kpi_card(st, f"Best R² ({'RF' if 'Random' in best_name else 'LR'})", f"{best_res.r2:.3f}", f"MAE: {best_res.mae:.2f} | RMSE: {best_res.rmse:.2f}", SUCCESS)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="section-note">
                <strong>Project Goal:</strong> Replace manual guesswork in college canteen cooking with
                data-driven daily demand forecasting and proactive food-wastage risk alerts, using
                weather, campus attendance, historical sales, calendar days, and festival/exam indicators.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1.25, 1.0])
        with col_left:
            st.pyplot(plot_demand_vs_sales_trend(clean_df), use_container_width=True)
        with col_right:
            st.pyplot(plot_item_demand_wastage(clean_df), use_container_width=True)

        st.subheader("Quick Summary by Food Item")
        item_summary = (
            clean_df.groupby("Food Item", as_index=False)
            .agg(
                Records=("Food Demand", "count"),
                Avg_Demand=("Food Demand", "mean"),
                Avg_Prepared=("Quantity Prepared", "mean"),
                Avg_Sales=("Actual Sales", "mean"),
                Avg_Wastage=("Food Wastage", "mean"),
            )
            .sort_values("Avg_Demand", ascending=False)
        )
        item_summary["Wastage_Rate_%"] = (item_summary["Avg_Wastage"] / item_summary["Avg_Prepared"]) * 100
        st.dataframe(
            item_summary.style.format({
                "Avg_Demand": "{:.1f}",
                "Avg_Prepared": "{:.1f}",
                "Avg_Sales": "{:.1f}",
                "Avg_Wastage": "{:.1f}",
                "Wastage_Rate_%": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # PAGE 2: DEMAND PREDICTION
    # ------------------------------------------------------------------
    elif page == "🔮 Demand Prediction":
        st.subheader("Interactive Food Demand & Wastage Risk Predictor")
        st.markdown(
            """
            <div class="section-note">
                Enter the expected canteen conditions below. Both <strong>Linear Regression</strong> and
                <strong>Random Forest Regressor</strong> predict demand, and the system estimates
                over-preparation (food wastage) or stockout risk against your planned cooking quantity.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_form, col_result = st.columns([1.05, 1.15], gap="large")

        with col_form:
            with st.form("prediction_form"):
                st.markdown("#### 1. Kitchen & Calendar Inputs")
                food_items = sorted(clean_df["Food Item"].unique().tolist())
                food_item = st.selectbox("Food Item", food_items, index=food_items.index("Veg Thali"))

                f1, f2 = st.columns(2)
                with f1:
                    day = st.selectbox("Day of Week", DAY_ORDER, index=0)
                    weather = st.selectbox("Weather Condition", WEATHER_ORDER, index=0)
                with f2:
                    month = st.slider("Month (1 = Jan, 12 = Dec)", min_value=1, max_value=12, value=9)
                    occasion = st.selectbox("Festival or Holiday", OCCASION_ORDER, index=0)

                item_median_sales = int(round(clean_df.loc[clean_df["Food Item"] == food_item, "Previous Sales"].median()))
                attendance = st.slider("Expected Student Attendance", min_value=100, max_value=1300, value=900, step=10)
                previous_sales = st.number_input(
                    "Previous Day's Sales (same food item)",
                    min_value=10,
                    max_value=500,
                    value=item_median_sales,
                    step=5,
                )

                st.markdown("#### 2. Wastage Risk Check")
                planned_qty = st.number_input(
                    "Planned Preparation Quantity (units/plates)",
                    min_value=10,
                    max_value=600,
                    value=int(round(item_median_sales * 1.12)),
                    step=5,
                    help="Compare your kitchen's planned cooking quantity against the ML predicted demand.",
                )

                selected_model_name = st.radio(
                    "Primary Model for Risk Estimation",
                    list(results.keys()),
                    index=list(results.keys()).index(best_name),
                    horizontal=True,
                )

                submitted = st.form_submit_button("🔮 Predict Demand & Wastage Risk", type="primary", use_container_width=True)

        # Compute live prediction (also shows an initial example before clicking submit)
        input_df = make_single_input(day, month, weather, attendance, int(previous_sales), food_item, occasion)
        pred_lr = float(max(1.0, res_lr.pipeline.predict(input_df)[0]))
        pred_rf = float(max(1.0, res_rf.pipeline.predict(input_df)[0]))
        primary_pred = pred_lr if selected_model_name == "Linear Regression" else pred_rf
        primary_rmse = results[selected_model_name].rmse
        risk = estimate_wastage_risk(primary_pred, planned_qty, primary_rmse)

        with col_result:
            st.markdown("#### Prediction Output")
            if submitted:
                st.success(f"Prediction updated for **{food_item}** on **{day}** ({weather}, {occasion}).")

            p1, p2, p3 = st.columns(3)
            with p1:
                _render_kpi_card(
                    st,
                    "Random Forest",
                    f"{pred_rf:.0f} units",
                    f"RMSE ±{res_rf.rmse:.1f}",
                    PRIMARY,
                )
            with p2:
                _render_kpi_card(
                    st,
                    "Linear Regression",
                    f"{pred_lr:.0f} units",
                    f"RMSE ±{res_lr.rmse:.1f}",
                    SECONDARY,
                )
            with p3:
                _render_kpi_card(
                    st,
                    "Recommended Prep",
                    f"{risk['recommended_qty']} units",
                    "Includes small safety buffer",
                    SUCCESS,
                )

            st.markdown(
                f"""
                <div class="risk-card" style="background: {risk['bg_color']}; border-left: 6px solid {risk['badge_color']};">
                    <div style="font-size: 0.8rem; font-weight: 700; color: {risk['badge_color']}; text-transform: uppercase;">
                        Food Wastage Risk Indicator — {selected_model_name}
                    </div>
                    <div style="font-size: 1.55rem; font-weight: 800; color: #0F172A; margin: 0.15rem 0;">
                        {risk['level']}
                        <span style="font-size: 0.95rem; font-weight: 600; color: #334155;">
                            (Est. Surplus: {risk['surplus_units']:+d} units · Wastage: {risk['wastage_pct']:.1f}%)
                        </span>
                    </div>
                    <div style="font-size: 0.92rem; color: #1E293B; margin-bottom: 0.35rem;">{risk['summary']}</div>
                    <div style="font-size: 0.88rem; color: #334155;"><strong>Kitchen Action:</strong> {risk['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Visual comparison bar for the single scenario
            fig, ax = plt.subplots(figsize=(6.8, 3.1))
            labels = ["Linear\nRegression", "Random\nForest", "Recommended\nPrep", "Planned\nQuantity"]
            vals = [pred_lr, pred_rf, risk["recommended_qty"], float(planned_qty)]
            colors = [SECONDARY, PRIMARY, SUCCESS, risk["badge_color"]]
            bars = ax.bar(labels, vals, color=colors, width=0.56)
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, fontweight="bold")
            ax.set_ylabel("Units / Plates")
            ax.set_title(f"Forecast vs Planned Preparation — {food_item}")
            ax.set_ylim(0, max(vals) * 1.24)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)

            # Scenario details table
            st.caption("Input Feature Summary Sent to Trained Pipelines")
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 3: MODEL COMPARISON
    # ------------------------------------------------------------------
    elif page == "⚖️ Model Comparison":
        st.subheader("Model Evaluation, Comparison & Preprocessing Audit")
        st.markdown(
            f"""
            <div class="section-note">
                Models are evaluated on a held-out <strong>20% test set ({training['test_size']} rows)</strong>
                plus <strong>5-fold Cross-Validation</strong>. To eliminate target leakage,
                <code>Quantity Prepared</code>, <code>Actual Sales</code>, and <code>Food Wastage</code>
                are strictly excluded from model input features.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Comparison table
        comp_df = pd.DataFrame([
            {
                "Model": r.name,
                "Test MAE": r.mae,
                "Test RMSE": r.rmse,
                "Test R²": r.r2,
                "5-Fold CV R² (Mean ± Std)": f"{r.cv_r2_mean:.3f} ± {r.cv_r2_std:.3f}",
                "5-Fold CV MAE": r.cv_mae_mean,
                "Selected Best": "✅ Best" if r.name == best_name else "—",
            }
            for r in (res_lr, res_rf)
        ])
        st.dataframe(
            comp_df.style.format({
                "Test MAE": "{:.2f}",
                "Test RMSE": "{:.2f}",
                "Test R²": "{:.4f}",
                "5-Fold CV MAE": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        r2_gain = (best_res.r2 - min(res_lr.r2, res_rf.r2)) * 100
        mae_reduction = ((max(res_lr.mae, res_rf.mae) - best_res.mae) / max(res_lr.mae, res_rf.mae)) * 100
        st.info(
            f"**Finding:** **{best_name}** outperforms the baseline model by **+{r2_gain:.1f} percentage points in R²** "
            f"and reduces **MAE by {mae_reduction:.1f}%**, because tree ensembles naturally capture nonlinear "
            "interactions such as rainy-day Samosa spikes and hot-day Cold Coffee surges."
        )

        st.pyplot(plot_model_comparison_bars(res_lr, res_rf), use_container_width=True)
        st.pyplot(plot_actual_vs_predicted(res_lr, res_rf), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(plot_residuals(res_lr, res_rf), use_container_width=True)
        with c2:
            st.pyplot(plot_feature_importance(training["feature_importance_grouped"]), use_container_width=True)

        st.markdown("#### Preprocessing & Missing-Value Handling Audit")
        p1, p2 = st.columns(2)
        with p1:
            st.write(f"- **Raw Dataset Shape:** {report.raw_rows:,} rows × {report.raw_cols} columns")
            st.write(f"- **Duplicate Rows Removed:** {report.duplicates_removed}")
            st.write(f"- **Train / Test Split:** {training['train_size']} / {training['test_size']} (80% / 20%)")
            st.write(f"- **Excluded Leakage Columns:** `{', '.join(report.excluded_leakage_cols)}`")
        with p2:
            if report.missing_before:
                miss_df = pd.DataFrame([
                    {
                        "Column": col,
                        "Missing Count": cnt,
                        "Handling Strategy": report.imputation_strategies.get(col, "Imputed in pipeline"),
                    }
                    for col, cnt in report.missing_before.items()
                ])
                st.dataframe(miss_df, use_container_width=True, hide_index=True)
            else:
                st.success("No missing values detected in raw dataset.")

    # ------------------------------------------------------------------
    # PAGE 4: SALES & DEMAND ANALYTICS
    # ------------------------------------------------------------------
    elif page == "📈 Sales & Demand Analytics":
        st.subheader("Exploratory Sales, Demand & Wastage Analytics")
        st.markdown(
            """
            <div class="section-note">
                Explore how day of the week, weather shifts, campus attendance, and holidays influence
                canteen meal demand and wastage patterns across all six menu items.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.pyplot(plot_heatmap_item_day(clean_df), use_container_width=True)

        a1, a2 = st.columns(2)
        with a1:
            st.pyplot(plot_weather_boxplot(clean_df), use_container_width=True)
        with a2:
            st.pyplot(plot_attendance_scatter(clean_df), use_container_width=True)

        st.pyplot(plot_occasion_bar(clean_df), use_container_width=True)

        # Item-specific weather breakdown
        st.markdown("#### Weather Sensitivity by Food Item (Avg Demand)")
        w_pivot = clean_df.pivot_table(index="Food Item", columns="Weather", values="Food Demand", aggfunc="mean")
        w_cols = [w for w in WEATHER_ORDER if w in w_pivot.columns]
        st.dataframe(w_pivot[w_cols].style.format("{:.1f}").background_gradient(cmap="PuBuGn", axis=1), use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 5: DATASET EXPLORER
    # ------------------------------------------------------------------
    elif page == "🗂️ Dataset Explorer":
        st.subheader("Dataset Preview & Documentation")
        st.warning(
            "**Data Integrity Notice:** `campus_canteen_dataset.csv` is a **synthetic (simulated) academic dataset** "
            "created for B.Tech project demonstration. It models realistic college canteen dynamics and is NOT "
            "collected from a live campus POS system."
        )

        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            sel_items = st.multiselect("Filter Food Item", sorted(clean_df["Food Item"].unique()), default=[])
        with fc2:
            sel_weather = st.multiselect("Filter Weather", WEATHER_ORDER, default=[])
        with fc3:
            sel_occasion = st.multiselect("Filter Occasion", OCCASION_ORDER, default=[])
        with fc4:
            sel_days = st.multiselect("Filter Day", DAY_ORDER, default=[])

        filtered = raw_df.copy()
        if sel_items:
            filtered = filtered[filtered["Food Item"].isin(sel_items)]
        if sel_weather:
            filtered = filtered[filtered["Weather"].isin(sel_weather)]
        if sel_occasion:
            filtered = filtered[filtered["Festival or Holiday"].isin(sel_occasion)]
        if sel_days:
            filtered = filtered[filtered["Day"].isin(sel_days)]

        st.write(f"Showing **{len(filtered):,}** of **{len(raw_df):,}** raw records (including original missing cells before pipeline imputation).")
        st.dataframe(filtered.head(150), use_container_width=True, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Dataset (CSV)",
            data=csv_bytes,
            file_name="campus_canteen_filtered.csv",
            mime="text/csv",
        )

        st.markdown("#### Summary Statistics (Numeric Columns)")
        st.dataframe(raw_df.describe().T.style.format("{:.2f}"), use_container_width=True)

        st.markdown("#### Data Dictionary")
        dict_df = pd.DataFrame([
            ("Date", "Date (YYYY-MM-DD)", "Calendar date of observation (used to derive Month, Day_Num, Is_Weekend)"),
            ("Day", "Categorical", "Day of week (Monday–Sunday)"),
            ("Weather", "Categorical", "Observed weather condition (Sunny, Hot, Cloudy, Rainy, Cold)"),
            ("Student Attendance", "Numeric", "Estimated students present on campus that day"),
            ("Previous Sales", "Numeric", "Previous day's actual sales for the same food item"),
            ("Food Item", "Categorical", "Menu item (6 popular college canteen items)"),
            ("Festival or Holiday", "Categorical", "Academic/event flag (Regular Day, Exam Week, Campus Event, Festival, Holiday)"),
            ("Quantity Prepared", "Numeric (Leakage-excluded)", "Kitchen preparation quantity (used only for wastage accounting)"),
            ("Food Demand", "Numeric (Target)", "Actual student demand (plates/units) predicted by ML models"),
            ("Actual Sales", "Numeric (Leakage-excluded)", "Units actually sold = min(Food Demand, Quantity Prepared)"),
            ("Food Wastage", "Numeric (Leakage-excluded)", "Unsold food = max(0, Quantity Prepared − Actual Sales)"),
        ], columns=["Column", "Type", "Description"])
        st.dataframe(dict_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_dashboard()
