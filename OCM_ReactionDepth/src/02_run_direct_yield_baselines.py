"""
Fixed-Default Direct-Yield Baseline Comparison
==============================================

This script evaluates standard direct-yield machine-learning baselines
under the same split and descriptor protocol used for the Reaction-depth model.

Run from project root:
    python src/02_run_direct_yield_baselines.py

Inputs:
    data/catalyst_data.csv
    data/MP_metal_descriptor_snapshot_FIXED.csv
    data/MP_support_descriptor_snapshot_FIXED.csv

Outputs:
    outputs/FixedDefault_DirectYield_Baseline_Comparison_FIXED_DESCRIPTOR.csv
    outputs/FixedDefault_DirectYield_Baseline_Metadata_FIXED_DESCRIPTOR.json
"""

# =============================================================================
# Imports
# =============================================================================

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from xgboost import XGBRegressor
from scipy.stats import spearmanr


# =============================================================================
# Project paths
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "catalyst_data.csv"
METAL_SNAPSHOT_PATH = DATA_DIR / "MP_metal_descriptor_snapshot_FIXED.csv"
SUPPORT_SNAPSHOT_PATH = DATA_DIR / "MP_support_descriptor_snapshot_FIXED.csv"

FEATURE_MATRIX_PATH = OUTPUT_DIR / "Baseline_FeatureMatrix_FIXED_DESCRIPTOR_VERSION.csv"
FEATURE_SCALER_PATH = OUTPUT_DIR / "Baseline_FeatureScaler_FIXED_DESCRIPTOR_VERSION.json"

RESULT_TABLE_PATH = OUTPUT_DIR / "FixedDefault_DirectYield_Baseline_Comparison_FIXED_DESCRIPTOR.csv"
TOPK_TABLE_PATH = OUTPUT_DIR / "FixedDefault_DirectYield_TopK_Screening_FIXED_DESCRIPTOR.csv"
METADATA_PATH = OUTPUT_DIR / "FixedDefault_DirectYield_Baseline_Metadata_FIXED_DESCRIPTOR.json"


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

THRESHOLD_YIELD = 11.5
TOP_K_LIST = [10, 20, 50, 100, 200]
HIT_THRESHOLD = 15.0

TARGET_COLUMN = "C2y"


# =============================================================================
# Output control
# =============================================================================

SAVE_FEATURE_SNAPSHOTS = False
SAVE_TOPK_OUTPUTS = False
SAVE_CANDIDATE_LISTS = False
SAVE_METADATA = True


# =============================================================================
# Fixed baseline hyperparameters
# =============================================================================

FIXED_BASELINE_PARAMS = {
    "Random forest": {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "random_state": SEED,
        "n_jobs": -1,
    },
    "XGBoost": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": SEED,
        "objective": "reg:squarederror",
        "n_jobs": -1,
    },
    "Ridge regression": {
        "alpha": 1.0,
    },
    "Polynomial ridge (deg=2)": {
        "degree": 2,
        "alpha": 1.0,
    },
}

MODEL_ORDER = [
    "Random forest",
    "XGBoost",
    "Ridge regression",
    "Polynomial ridge (deg=2)",
]


# =============================================================================
# Feature columns
# =============================================================================

BASE_CONDITIONS = [
    "Temp",
    "Total_flow",
    "Ar_flow",
    "CH4_flow",
    "O2_flow",
    "CT",
]

COMPOSITION_COLUMNS = [
    "M1_mol%",
    "M2_mol%",
    "M3_mol%",
]

SUPPORT_COLUMNS = [
    "Sup_E",
    "Sup_BG",
    "Sup_D",
]

METAL_COLUMNS = [
    "M1_EN", "M1_Rad", "M1_M", "M1_Hf", "Has_M1",
    "M2_EN", "M2_Rad", "M2_M", "M2_Hf", "Has_M2",
    "M3_EN", "M3_Rad", "M3_M", "M3_Hf", "Has_M3",
]

FEATURE_COLUMNS = (
    BASE_CONDITIONS
    + COMPOSITION_COLUMNS
    + SUPPORT_COLUMNS
    + METAL_COLUMNS
)

REQUIRED_RAW_COLUMNS = [
    "Support",
    "M1",
    "M2",
    "M3",
    "Temp",
    "Total_flow",
    "Ar_flow",
    "CH4_flow",
    "O2_flow",
    "CT",
    "M1_mol%",
    "M2_mol%",
    "M3_mol%",
    TARGET_COLUMN,
]


# =============================================================================
# Utility functions
# =============================================================================

def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def print_header(title: str, width: int = 80) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0

    rho, _ = spearmanr(y_true, y_pred)

    if np.isnan(rho):
        return 0.0

    return float(rho)


def safe_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return np.nan

    return float(mean_absolute_error(y_true, y_pred))


def make_safe_model_name(model_name: str) -> str:
    return (
        model_name
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "")
        .replace("-", "_")
    )


def path_to_str(path: Path) -> str:
    return str(path.relative_to(ROOT))


# =============================================================================
# Descriptor handling
# =============================================================================

def load_descriptor_snapshots(
    metal_path: Path = METAL_SNAPSHOT_PATH,
    support_path: Path = SUPPORT_SNAPSHOT_PATH,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:

    if not metal_path.exists():
        raise FileNotFoundError(
            f"Metal descriptor snapshot not found: {metal_path}\n"
            "Expected file: data/MP_metal_descriptor_snapshot_FIXED.csv"
        )

    if not support_path.exists():
        raise FileNotFoundError(
            f"Support descriptor snapshot not found: {support_path}\n"
            "Expected file: data/MP_support_descriptor_snapshot_FIXED.csv"
        )

    metal_snapshot_df = pd.read_csv(metal_path, index_col=0)
    support_snapshot_df = pd.read_csv(support_path, index_col=0)

    metal_data_db = {
        idx: row.values.astype(float).tolist()
        for idx, row in metal_snapshot_df.iterrows()
    }

    support_db = {
        idx: row.values.astype(float).tolist()
        for idx, row in support_snapshot_df.iterrows()
    }

    print("\n[Descriptor snapshot loaded]")
    print(f"Metal descriptor snapshot     : {path_to_str(metal_path)}")
    print(f"Support descriptor snapshot   : {path_to_str(support_path)}")
    print(f"Number of metal descriptors   : {len(metal_data_db)}")
    print(f"Number of support descriptors : {len(support_db)}")

    return metal_data_db, support_db


def get_metal_features(
    metal: str,
    metal_data_db: Dict[str, List[float]],
) -> List[float]:
    return metal_data_db.get(metal, [0.0, 0.0, 0.0, 0.0])


def get_support_features(
    support: str,
    support_db: Dict[str, List[float]],
) -> List[float]:
    return support_db.get(support, [0.0, 0.0, 0.0])


# =============================================================================
# Dataset preparation
# =============================================================================

def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Expected file: data/catalyst_data.csv"
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df


def check_raw_columns(df: pd.DataFrame) -> None:
    missing_raw_cols = [
        col for col in REQUIRED_RAW_COLUMNS
        if col not in df.columns
    ]

    if missing_raw_cols:
        raise ValueError(f"Missing raw columns: {missing_raw_cols}")


def add_descriptor_features(
    df: pd.DataFrame,
    metal_data_db: Dict[str, List[float]],
    support_db: Dict[str, List[float]],
) -> pd.DataFrame:

    sup_df = pd.DataFrame(
        [get_support_features(s, support_db) for s in df["Support"]],
        columns=["Sup_E", "Sup_BG", "Sup_D"],
    )

    m1_df = pd.DataFrame(
        [get_metal_features(x, metal_data_db) for x in df["M1"]],
        columns=["M1_EN", "M1_Rad", "M1_M", "M1_Hf"],
    )

    m2_df = pd.DataFrame(
        [get_metal_features(x, metal_data_db) for x in df["M2"]],
        columns=["M2_EN", "M2_Rad", "M2_M", "M2_Hf"],
    )

    m3_df = pd.DataFrame(
        [get_metal_features(x, metal_data_db) for x in df["M3"]],
        columns=["M3_EN", "M3_Rad", "M3_M", "M3_Hf"],
    )

    flags_df = pd.DataFrame({
        "Has_M1": (df["M1"] != "n.a.").astype(float),
        "Has_M2": (df["M2"] != "n.a.").astype(float),
        "Has_M3": (df["M3"] != "n.a.").astype(float),
    })

    df_enhanced = pd.concat(
        [
            df.reset_index(drop=True),
            sup_df.reset_index(drop=True),
            m1_df.reset_index(drop=True),
            m2_df.reset_index(drop=True),
            m3_df.reset_index(drop=True),
            flags_df.reset_index(drop=True),
        ],
        axis=1,
    )

    return df_enhanced


def check_feature_columns(df_enhanced: pd.DataFrame) -> None:
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_cols = [
        col for col in required_cols
        if col not in df_enhanced.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing columns after descriptor generation: {missing_cols}"
        )


def split_dataset(
    df_enhanced: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:

    low_yield_df = df_enhanced[
        df_enhanced[TARGET_COLUMN] <= THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    high_yield_df = df_enhanced[
        df_enhanced[TARGET_COLUMN] > THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    train_df, int_df = train_test_split(
        low_yield_df,
        test_size=0.1,
        random_state=SEED,
    )

    train_df = train_df.reset_index(drop=True)
    int_df = int_df.reset_index(drop=True)
    high_yield_df = high_yield_df.reset_index(drop=True)

    train_df["split_type"] = "TRAIN"
    int_df["split_type"] = "INT"
    high_yield_df["split_type"] = "EX"

    test_df = pd.concat(
        [high_yield_df, int_df],
        axis=0,
    ).reset_index(drop=True)

    return train_df, int_df, high_yield_df, test_df, len(low_yield_df)


def build_scaled_arrays(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:

    x_train_raw = np.nan_to_num(
        train_df[FEATURE_COLUMNS].values.astype(np.float32)
    )

    x_test_raw = np.nan_to_num(
        test_df[FEATURE_COLUMNS].values.astype(np.float32)
    )

    y_train = train_df[TARGET_COLUMN].values.astype(np.float32)
    y_test = test_df[TARGET_COLUMN].values.astype(np.float32)

    split_type_array = test_df["split_type"].values

    mask_int = split_type_array == "INT"
    mask_ex = split_type_array == "EX"

    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(x_train_raw)
    x_test = x_scaler.transform(x_test_raw)

    return x_train, x_test, y_train, y_test, mask_int, mask_ex, x_scaler


def save_scaler_parameters(
    x_scaler: StandardScaler,
) -> None:

    scaler_params = {
        "feature_cols": FEATURE_COLUMNS,
        "mean": x_scaler.mean_.tolist(),
        "scale": x_scaler.scale_.tolist(),
    }

    with open(FEATURE_SCALER_PATH, "w", encoding="utf-8") as f:
        json.dump(
            scaler_params,
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# Metrics and screening
# =============================================================================

def compute_region_metrics(
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:

    y_true = y_true_all[mask]
    y_pred = y_pred_all[mask]

    return {
        "MAE": safe_mae(y_true, y_pred),
        "Spearman": safe_spearman(y_true, y_pred),
        "N": len(y_true),
    }


def compute_topk_screening(
    model_name: str,
    test_df: pd.DataFrame,
    true_y_all: np.ndarray,
    pred_y_all: np.ndarray,
    mask_ex: np.ndarray,
    hit_threshold: float = HIT_THRESHOLD,
    top_k_list: List[int] = TOP_K_LIST,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    true_ex = true_y_all[mask_ex]
    pred_ex = pred_y_all[mask_ex]

    ex_screen_df = test_df.loc[mask_ex].copy().reset_index(drop=True)

    ex_screen_df["Observed C2y (%)"] = true_ex
    ex_screen_df["Predicted C2y (%)"] = pred_ex

    ex_screen_df["Absolute error vs observed C2y"] = np.abs(
        ex_screen_df["Observed C2y (%)"]
        - ex_screen_df["Predicted C2y (%)"]
    )

    ex_screen_df = ex_screen_df.sort_values(
        "Predicted C2y (%)",
        ascending=False,
    ).reset_index(drop=True)

    ex_screen_df["Predicted rank"] = np.arange(
        1,
        len(ex_screen_df) + 1,
    )

    baseline_hit_rate = (
        ex_screen_df["Observed C2y (%)"] >= hit_threshold
    ).mean()

    rows = []

    for k in top_k_list:
        k_eff = min(k, len(ex_screen_df))
        topk_df = ex_screen_df.head(k_eff)

        hit_rate = (
            topk_df["Observed C2y (%)"] >= hit_threshold
        ).mean()

        enrichment_factor = (
            hit_rate / baseline_hit_rate
            if baseline_hit_rate > 0
            else np.nan
        )

        rows.append({
            "Model": model_name,
            "Top-K": k_eff,
            "Mean observed C2y (%)": topk_df["Observed C2y (%)"].mean(),
            "Median observed C2y (%)": topk_df["Observed C2y (%)"].median(),
            "Max observed C2y (%)": topk_df["Observed C2y (%)"].max(),
            "Mean predicted C2y (%)": topk_df["Predicted C2y (%)"].mean(),
            "MAE within Top-K vs observed C2y": topk_df["Absolute error vs observed C2y"].mean(),
            f"Hit rate observed C2y >= {hit_threshold} (%)": hit_rate * 100.0,
            "Baseline hit rate in EX pool (%)": baseline_hit_rate * 100.0,
            "Enrichment factor": enrichment_factor,
        })

    topk_result_df = pd.DataFrame(rows)

    return topk_result_df, ex_screen_df


def evaluate_and_store_model(
    model_name: str,
    y_pred: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
    results: List[Dict[str, object]],
    topk_all_rows: List[pd.DataFrame],
    candidate_dfs: Dict[str, pd.DataFrame],
) -> None:

    int_metrics = compute_region_metrics(
        y_test,
        y_pred,
        mask_int,
    )

    ex_metrics = compute_region_metrics(
        y_test,
        y_pred,
        mask_ex,
    )

    results.append({
        "Model": model_name,
        "Prediction target": "C2 yield",
        "MAE (INT)": int_metrics["MAE"],
        "ρ (INT)": int_metrics["Spearman"],
        "MAE (EX)": ex_metrics["MAE"],
        "ρ (EX)": ex_metrics["Spearman"],
        "N (INT)": int_metrics["N"],
        "N (EX)": ex_metrics["N"],
    })

    topk_df, candidates_df = compute_topk_screening(
        model_name=model_name,
        test_df=test_df,
        true_y_all=y_test,
        pred_y_all=y_pred,
        mask_ex=mask_ex,
        hit_threshold=HIT_THRESHOLD,
        top_k_list=TOP_K_LIST,
    )

    topk_all_rows.append(topk_df)
    candidate_dfs[model_name] = candidates_df


# =============================================================================
# Model training
# =============================================================================

def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:

    print_header("[Training] Random Forest", width=70)

    set_random_seed(SEED)

    model = RandomForestRegressor(
        **FIXED_BASELINE_PARAMS["Random forest"]
    )

    model.fit(x_train, y_train)

    return model.predict(x_test)


def train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:

    print_header("[Training] XGBoost", width=70)

    set_random_seed(SEED)

    model = XGBRegressor(
        **FIXED_BASELINE_PARAMS["XGBoost"]
    )

    model.fit(x_train, y_train)

    return model.predict(x_test)


def train_ridge_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:

    print_header("[Training] Ridge Regression", width=70)

    model = Ridge(
        **FIXED_BASELINE_PARAMS["Ridge regression"]
    )

    model.fit(x_train, y_train)

    return model.predict(x_test)


def train_polynomial_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:

    print_header("[Training] Polynomial Ridge", width=70)

    poly_params = FIXED_BASELINE_PARAMS["Polynomial ridge (deg=2)"]

    poly = PolynomialFeatures(
        degree=poly_params["degree"],
        include_bias=False,
    )

    x_train_poly = poly.fit_transform(x_train)
    x_test_poly = poly.transform(x_test)

    model = Ridge(alpha=poly_params["alpha"])
    model.fit(x_train_poly, y_train)

    return model.predict(x_test_poly)


def train_and_evaluate_baselines(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:

    results = []
    topk_all_rows = []
    candidate_dfs = {}

    rf_pred = train_random_forest(x_train, y_train, x_test)

    evaluate_and_store_model(
        model_name="Random forest",
        y_pred=rf_pred,
        y_test=y_test,
        test_df=test_df,
        mask_int=mask_int,
        mask_ex=mask_ex,
        results=results,
        topk_all_rows=topk_all_rows,
        candidate_dfs=candidate_dfs,
    )

    xgb_pred = train_xgboost(x_train, y_train, x_test)

    evaluate_and_store_model(
        model_name="XGBoost",
        y_pred=xgb_pred,
        y_test=y_test,
        test_df=test_df,
        mask_int=mask_int,
        mask_ex=mask_ex,
        results=results,
        topk_all_rows=topk_all_rows,
        candidate_dfs=candidate_dfs,
    )

    ridge_pred = train_ridge_regression(x_train, y_train, x_test)

    evaluate_and_store_model(
        model_name="Ridge regression",
        y_pred=ridge_pred,
        y_test=y_test,
        test_df=test_df,
        mask_int=mask_int,
        mask_ex=mask_ex,
        results=results,
        topk_all_rows=topk_all_rows,
        candidate_dfs=candidate_dfs,
    )

    poly_pred = train_polynomial_ridge(x_train, y_train, x_test)

    evaluate_and_store_model(
        model_name="Polynomial ridge (deg=2)",
        y_pred=poly_pred,
        y_test=y_test,
        test_df=test_df,
        mask_int=mask_int,
        mask_ex=mask_ex,
        results=results,
        topk_all_rows=topk_all_rows,
        candidate_dfs=candidate_dfs,
    )

    result_df = pd.DataFrame(results)

    result_df["Model"] = pd.Categorical(
        result_df["Model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    result_df = result_df.sort_values("Model").reset_index(drop=True)

    topk_all_df = pd.concat(
        topk_all_rows,
        axis=0,
    ).reset_index(drop=True)

    return result_df, topk_all_df, candidate_dfs


# =============================================================================
# Saving
# =============================================================================

def save_result_tables(
    result_df: pd.DataFrame,
    topk_all_df: pd.DataFrame,
    candidate_dfs: Dict[str, pd.DataFrame],
) -> None:

    saved_files = []

    result_df.to_csv(RESULT_TABLE_PATH, index=False)
    saved_files.append(RESULT_TABLE_PATH)

    if SAVE_TOPK_OUTPUTS:
        topk_all_df.to_csv(TOPK_TABLE_PATH, index=False)
        saved_files.append(TOPK_TABLE_PATH)

    if SAVE_CANDIDATE_LISTS:
        candidate_info_cols = [
            "Predicted rank",
            "Observed C2y (%)",
            "Predicted C2y (%)",
            "Absolute error vs observed C2y",
            "Temp",
            "Total_flow",
            "Ar_flow",
            "CH4_flow",
            "O2_flow",
            "CT",
            "M1",
            "M2",
            "M3",
            "M1_mol%",
            "M2_mol%",
            "M3_mol%",
            "Support",
        ]

        for model_name, candidate_df in candidate_dfs.items():
            safe_name = make_safe_model_name(model_name)

            cols = [
                col for col in candidate_info_cols
                if col in candidate_df.columns
            ]

            output_path = (
                OUTPUT_DIR
                / f"FixedDefault_DirectYield_TopRanked_{safe_name}_FIXED_DESCRIPTOR.csv"
            )

            candidate_df[cols].to_csv(output_path, index=False)
            saved_files.append(output_path)

    print("\nSaved result files:")
    for file_path in saved_files:
        print(f" - {path_to_str(file_path)}")


def save_metadata() -> None:

    metadata = {
        "protocol": {
            "description": (
                "Fixed-default direct-yield baseline comparison. "
                "Only standard direct-yield ML models were used. "
                "The PyTorch direct-yield MLP was removed. "
                "All models used fixed hyperparameters without validation tuning. "
                "No high-yield data were used for model selection."
            ),
            "hyperparameter_tuning": "None",
            "train": "90% of low-yield data based on observed C2y <= 11.5",
            "interpolation_test": "10% of low-yield data based on observed C2y <= 11.5",
            "extrapolation_test": "all high-yield data based on observed C2y > 11.5",
            "split_basis": "Observed C2y(%)",
            "threshold_yield": THRESHOLD_YIELD,
            "hit_threshold_topk": HIT_THRESHOLD,
            "seed": SEED,
            "mlp_baseline": "Removed",
        },
        "descriptor_snapshot": {
            "metal_descriptor_file": path_to_str(METAL_SNAPSHOT_PATH),
            "support_descriptor_file": path_to_str(SUPPORT_SNAPSHOT_PATH),
            "feature_matrix_file": (
                path_to_str(FEATURE_MATRIX_PATH)
                if SAVE_FEATURE_SNAPSHOTS
                else "Not saved"
            ),
            "feature_scaler_file": (
                path_to_str(FEATURE_SCALER_PATH)
                if SAVE_FEATURE_SNAPSHOTS
                else "Not saved"
            ),
            "materials_project_api_called": False,
        },
        "fixed_baseline_params": FIXED_BASELINE_PARAMS,
        "feature_cols": FEATURE_COLUMNS,
        "model_order": MODEL_ORDER,
        "saved_outputs": {
            "comparison_table": path_to_str(RESULT_TABLE_PATH),
            "metadata": (
                path_to_str(METADATA_PATH)
                if SAVE_METADATA
                else "Not saved"
            ),
            "topk_outputs_saved": SAVE_TOPK_OUTPUTS,
            "candidate_lists_saved": SAVE_CANDIDATE_LISTS,
            "feature_snapshots_saved": SAVE_FEATURE_SNAPSHOTS,
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(f" - {path_to_str(METADATA_PATH)}")


# =============================================================================
# Reporting
# =============================================================================

def print_initial_protocol() -> None:

    print("Fixed-default direct-yield baseline comparison")
    print(f"Project root                : {ROOT}")
    print(f"DATA_PATH                   : {path_to_str(DATA_PATH)}")
    print(f"THRESHOLD_YIELD             : {THRESHOLD_YIELD}")
    print(f"HIT_THRESHOLD               : {HIT_THRESHOLD}")
    print(f"Metal descriptor snapshot   : {path_to_str(METAL_SNAPSHOT_PATH)}")
    print(f"Support descriptor snapshot : {path_to_str(SUPPORT_SNAPSHOT_PATH)}")

    print("\n[Output control]")
    print(f"SAVE_FEATURE_SNAPSHOTS : {SAVE_FEATURE_SNAPSHOTS}")
    print(f"SAVE_TOPK_OUTPUTS      : {SAVE_TOPK_OUTPUTS}")
    print(f"SAVE_CANDIDATE_LISTS   : {SAVE_CANDIDATE_LISTS}")
    print(f"SAVE_METADATA          : {SAVE_METADATA}")


def print_split_summary(
    low_yield_total: int,
    train_df: pd.DataFrame,
    int_df: pd.DataFrame,
    high_yield_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:

    print("\n[Data Split: based on observed C2y]")
    print(f"Low-yield total      : {low_yield_total}")
    print(f"Train                : {len(train_df)}")
    print(f"Interpolation test   : {len(int_df)}")
    print(f"Extrapolation test   : {len(high_yield_df)}")
    print(f"Final test total     : {len(test_df)}")

    print("\n[Observed C2y ranges]")
    print(
        f"Train observed C2y range : "
        f"{train_df[TARGET_COLUMN].min():.3f} - {train_df[TARGET_COLUMN].max():.3f}"
    )
    print(
        f"INT observed C2y range   : "
        f"{int_df[TARGET_COLUMN].min():.3f} - {int_df[TARGET_COLUMN].max():.3f}"
    )
    print(
        f"EX observed C2y range    : "
        f"{high_yield_df[TARGET_COLUMN].min():.3f} - {high_yield_df[TARGET_COLUMN].max():.3f}"
    )


def print_main_results(
    result_df: pd.DataFrame,
    topk_all_df: pd.DataFrame,
) -> None:

    print_header(
        "[Fixed-Default Direct-Yield Baseline Comparison]",
        width=120,
    )

    print(result_df.to_string(index=False))

    print_header(
        "[Top-K Catalyst Screening: Fixed-Default Baselines]",
        width=120,
    )

    print(topk_all_df.to_string(index=False))


def print_final_summary(result_df: pd.DataFrame) -> None:

    print_header("[Final Summary]", width=70)

    for _, row in result_df.iterrows():
        print(
            f"{str(row['Model']):28s} | "
            f"INT MAE={row['MAE (INT)']:.3f}, "
            f"INT rho={row['ρ (INT)']:.3f} | "
            f"EX MAE={row['MAE (EX)']:.3f}, "
            f"EX rho={row['ρ (EX)']:.3f}"
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:

    print_initial_protocol()
    set_random_seed(SEED)

    metal_data_db, support_db = load_descriptor_snapshots()

    df = load_dataset(DATA_PATH)
    check_raw_columns(df)

    df_enhanced = add_descriptor_features(
        df=df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    check_feature_columns(df_enhanced)

    if SAVE_FEATURE_SNAPSHOTS:
        df_enhanced[FEATURE_COLUMNS].to_csv(
            FEATURE_MATRIX_PATH,
            index=False,
        )

    train_df, int_df, high_yield_df, test_df, low_yield_total = split_dataset(
        df_enhanced
    )

    print_split_summary(
        low_yield_total=low_yield_total,
        train_df=train_df,
        int_df=int_df,
        high_yield_df=high_yield_df,
        test_df=test_df,
    )

    x_train, x_test, y_train, y_test, mask_int, mask_ex, x_scaler = build_scaled_arrays(
        train_df=train_df,
        test_df=test_df,
    )

    if SAVE_FEATURE_SNAPSHOTS:
        save_scaler_parameters(x_scaler)

    result_df, topk_all_df, candidate_dfs = train_and_evaluate_baselines(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        test_df=test_df,
        mask_int=mask_int,
        mask_ex=mask_ex,
    )

    print_main_results(
        result_df=result_df,
        topk_all_df=topk_all_df,
    )

    save_result_tables(
        result_df=result_df,
        topk_all_df=topk_all_df,
        candidate_dfs=candidate_dfs,
    )

    if SAVE_METADATA:
        save_metadata()

    print_final_summary(result_df)


if __name__ == "__main__":
    main()