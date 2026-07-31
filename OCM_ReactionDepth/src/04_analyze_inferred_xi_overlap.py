"""
Independent Reaction-Depth Inference and kNN Overlap Analysis
=============================================================

This script independently infers reaction-depth variables from experimental
inlet/outlet flows using nonnegative least squares (NNLS), then compares
distributional overlap between low-yield training data and test data in:

    1. Yield space
    2. Input feature space
    3. Inferred reaction-depth space

Run from project root:
    python src/04_analyze_independent_xi_overlap.py

Inputs:
    data/catalyst_data.csv
    data/MP_metal_descriptor_snapshot_FIXED.csv
    data/MP_support_descriptor_snapshot_FIXED.csv

Essential outputs:
    outputs/Overlap_kNN_Distance_Normalized_Summary_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv
    outputs/Overlap_kNN_Distance_InferredXi_OCM01234_FIXED_DESCRIPTOR_Metadata.json
    figures/JPCL_Overlap_kNN_Distance_InferredXi_OCM01234_2panel_FIXED_DESCRIPTOR.png
"""

# =============================================================================
# Imports
# =============================================================================

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from scipy.optimize import nnls
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import matplotlib.pyplot as plt
import matplotlib as mpl


# =============================================================================
# Project paths
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "catalyst_data.csv"

METAL_SNAPSHOT_PATH = DATA_DIR / "MP_metal_descriptor_snapshot_FIXED.csv"
SUPPORT_SNAPSHOT_PATH = DATA_DIR / "MP_support_descriptor_snapshot_FIXED.csv"

INFERRED_XI_ALL_PATH = OUTPUT_DIR / "catalyst_data_with_inferred_xi_nnls_OCM01234_observed_species_FIXED_DESCRIPTOR.csv"
INFERRED_XI_TRAIN_PATH = OUTPUT_DIR / "train_df_with_inferred_xi_nnls_OCM01234_observed_species_FIXED_DESCRIPTOR.csv"
INFERRED_XI_TEST_PATH = OUTPUT_DIR / "test_df_with_inferred_xi_nnls_OCM01234_observed_species_FIXED_DESCRIPTOR.csv"

RAW_DISTANCE_TABLE_PATH = OUTPUT_DIR / "Overlap_kNN_Distance_Analysis_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv"
RAW_DISTANCE_SUMMARY_PATH = OUTPUT_DIR / "Overlap_kNN_Distance_Summary_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv"

NORMALIZED_DISTANCE_TABLE_PATH = OUTPUT_DIR / "Overlap_kNN_Distance_Normalized_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv"
NORMALIZED_DISTANCE_SUMMARY_PATH = OUTPUT_DIR / "Overlap_kNN_Distance_Normalized_Summary_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv"

METADATA_PATH = OUTPUT_DIR / "Overlap_kNN_Distance_InferredXi_OCM01234_FIXED_DESCRIPTOR_Metadata.json"
FIGURE_PATH = FIGURE_DIR / "JPCL_Overlap_kNN_Distance_InferredXi_OCM01234_2panel_FIXED_DESCRIPTOR.png"


def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# Configuration
# =============================================================================

THRESHOLD_YIELD = 11.5
SEED = 42
K = 5

SELECTED_REACTIONS = (0, 1, 2, 3, 4)

EPS = 1e-8

SAVE_INFERRED_XI_TABLES = False
SAVE_RAW_DISTANCE_TABLE = False
SAVE_RAW_DISTANCE_SUMMARY = False
SAVE_NORMALIZED_DISTANCE_TABLE = False
SAVE_NORMALIZED_DISTANCE_SUMMARY = True
SAVE_METADATA = True
SAVE_FIGURE = True


# =============================================================================
# Species and reaction definitions
# =============================================================================

SPECIES_NAMES = [
    "CH4", "O2", "CO", "CO2",
    "C2H6", "C2H4", "H2", "H2O",
]

IDX_CH4 = 0
IDX_O2 = 1
IDX_CO = 2
IDX_CO2 = 3
IDX_C2H6 = 4
IDX_C2H4 = 5
IDX_H2 = 6
IDX_H2O = 7

OBSERVED_SPECIES_IDX = [
    IDX_CH4,
    IDX_CO,
    IDX_CO2,
    IDX_C2H6,
    IDX_C2H4,
]

OBSERVED_SPECIES_NAMES = [
    SPECIES_NAMES[i]
    for i in OBSERVED_SPECIES_IDX
]

REACTION_NAMES = [
    "Rxn 0: OCM to ethane",
    "Rxn 1: Incomplete oxidation of methane to CO",
    "Rxn 2: Complete oxidation of methane",
    "Rxn 3: Oxidative dehydrogenation of ethane",
    "Rxn 4: Incomplete oxidation of ethylene to CO",
    "Rxn 5: OCM to ethylene",
    "Rxn 6: Complete oxidation of ethylene",
    "Rxn 7: Ethane dehydrogenation",
    "Rxn 8: Complete oxidation of ethane",
    "Rxn 9: Incomplete oxidation of ethane to CO",
]

REACTION_EQUATIONS = [
    "4CH4 + O2 -> 2C2H6 + 2H2O",
    "2CH4 + 3O2 -> 2CO + 4H2O",
    "CH4 + 2O2 -> CO2 + 2H2O",
    "2C2H6 + O2 -> 2C2H4 + 2H2O",
    "C2H4 + 2O2 -> 2CO + 2H2O",
    "2CH4 + O2 -> C2H4 + 2H2O",
    "C2H4 + 3O2 -> 2CO2 + 2H2O",
    "C2H6 -> C2H4 + H2",
    "2C2H6 + 7O2 -> 4CO2 + 6H2O",
    "2C2H6 + 5O2 -> 4CO + 6H2O",
]

STOICHIOMETRY_MATRIX_10RXN = np.array([
    # Rxn0 Rxn1 Rxn2 Rxn3 Rxn4 Rxn5 Rxn6 Rxn7 Rxn8 Rxn9
    [-4.0, -2.0, -1.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0,  0.0],  # CH4
    [-1.0, -3.0, -2.0, -1.0, -2.0, -1.0, -3.0,  0.0, -7.0, -5.0],  # O2
    [ 0.0,  2.0,  0.0,  0.0,  2.0,  0.0,  0.0,  0.0,  0.0,  4.0],  # CO
    [ 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  2.0,  0.0,  4.0,  0.0],  # CO2
    [ 2.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0, -1.0, -2.0, -2.0],  # C2H6
    [ 0.0,  0.0,  0.0,  2.0, -1.0,  1.0, -1.0,  1.0,  0.0,  0.0],  # C2H4
    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],  # H2
    [ 2.0,  4.0,  2.0,  2.0,  2.0,  2.0,  2.0,  0.0,  6.0,  6.0],  # H2O
], dtype=float)

S_SUB = STOICHIOMETRY_MATRIX_10RXN[:, SELECTED_REACTIONS]
S_OBS = S_SUB[OBSERVED_SPECIES_IDX, :]


# =============================================================================
# Feature columns
# =============================================================================

FEATURE_COLS = [
    "Temp",
    "Total_flow",
    "Ar_flow",
    "CH4_flow",
    "O2_flow",
    "CT",

    "M1_mol%",
    "M2_mol%",
    "M3_mol%",

    "Sup_E",
    "Sup_BG",
    "Sup_D",

    "M1_EN", "M1_Rad", "M1_M", "M1_Hf", "Has_M1",
    "M2_EN", "M2_Rad", "M2_M", "M2_Hf", "Has_M2",
    "M3_EN", "M3_Rad", "M3_M", "M3_Hf", "Has_M3",
]

XI_COLS = [
    "xi_Rxn_0",
    "xi_Rxn_1",
    "xi_Rxn_2",
    "xi_Rxn_3",
    "xi_Rxn_4",
]

REQUIRED_RAW_COLS = [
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
    "C2y",
    "CH4_conv",
    "COy",
    "CO2y",
    "C2H6y",
    "C2H4y",
]


# =============================================================================
# Utility functions
# =============================================================================

def print_header(title: str, width: int = 80) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def configure_matplotlib_for_jpcl(font_size: int = 12) -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = [
        "Arial",
        "Helvetica",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.linewidth"] = 1.2
    mpl.rcParams["xtick.major.width"] = 1.2
    mpl.rcParams["ytick.major.width"] = 1.2
    mpl.rcParams["xtick.direction"] = "in"
    mpl.rcParams["ytick.direction"] = "in"
    mpl.rcParams["font.size"] = font_size
    mpl.rcParams["mathtext.fontset"] = "dejavusans"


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

    metal_snapshot_df = pd.read_csv(
        metal_path,
        index_col=0,
    )

    support_snapshot_df = pd.read_csv(
        support_path,
        index_col=0,
    )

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
    return metal_data_db.get(
        metal,
        [0.0, 0.0, 0.0, 0.0],
    )


def get_support_features(
    support: str,
    support_db: Dict[str, List[float]],
) -> List[float]:
    return support_db.get(
        support,
        [0.0, 0.0, 0.0],
    )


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

    return pd.concat(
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


# =============================================================================
# Data and NNLS inference
# =============================================================================

def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Expected file: data/catalyst_data.csv"
        )

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    missing_cols = [
        col for col in REQUIRED_RAW_COLS
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing raw columns: {missing_cols}")

    print("\n[Dataset loaded]")
    print(f"Data path : {path_to_str(path)}")
    print(f"Rows      : {len(df)}")
    print(f"Columns   : {len(df.columns)}")

    return df


def build_inlet_outlet_from_row(row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    ch4_in = float(row["CH4_flow"])
    o2_in = float(row["O2_flow"])

    ch4_conv = float(row["CH4_conv"])

    co_y = float(row["COy"])
    co2_y = float(row["CO2y"])
    c2h6_y = float(row["C2H6y"])
    c2h4_y = float(row["C2H4y"])

    ch4_out = ch4_in * (1.0 - ch4_conv / 100.0)

    co_out = (co_y / 100.0) * ch4_in
    co2_out = (co2_y / 100.0) * ch4_in

    c2h6_out = (c2h6_y / 100.0) * ch4_in / 2.0
    c2h4_out = (c2h4_y / 100.0) * ch4_in / 2.0

    n_in = np.array([
        ch4_in,
        o2_in,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ], dtype=float)

    n_out = np.array([
        ch4_out,
        0.0,
        co_out,
        co2_out,
        c2h6_out,
        c2h4_out,
        0.0,
        0.0,
    ], dtype=float)

    return n_in, n_out


def infer_xi_nnls_observed_species(
    n_in: np.ndarray,
    n_out: np.ndarray,
    s_obs: np.ndarray,
    observed_species_idx: List[int],
) -> Tuple[np.ndarray, float, float]:
    delta_n = n_out - n_in
    delta_n_obs = delta_n[observed_species_idx]

    xi, residual_norm = nnls(
        s_obs,
        delta_n_obs,
    )

    delta_n_recon_obs = s_obs @ xi

    recon_error_obs = np.linalg.norm(
        delta_n_obs - delta_n_recon_obs
    )

    return xi, residual_norm, recon_error_obs


def infer_xi_for_all_samples(df: pd.DataFrame) -> pd.DataFrame:
    xi_list = []
    residual_list = []
    recon_error_list = []

    for _, row in df.iterrows():
        n_in, n_out = build_inlet_outlet_from_row(row)

        xi_hat, residual_norm, recon_error_obs = infer_xi_nnls_observed_species(
            n_in=n_in,
            n_out=n_out,
            s_obs=S_OBS,
            observed_species_idx=OBSERVED_SPECIES_IDX,
        )

        xi_list.append(xi_hat)
        residual_list.append(residual_norm)
        recon_error_list.append(recon_error_obs)

    xi_array = np.vstack(xi_list)

    df_xi = pd.DataFrame(
        xi_array,
        columns=XI_COLS,
    )

    df_inferred = pd.concat(
        [
            df.reset_index(drop=True).copy(),
            df_xi.reset_index(drop=True),
        ],
        axis=1,
    )

    df_inferred["xi_residual_norm_observed_species"] = residual_list
    df_inferred["xi_recon_error_observed_species"] = recon_error_list
    df_inferred["xi_coupling_sum"] = df_inferred["xi_Rxn_0"]

    return df_inferred


# =============================================================================
# Split and overlap analysis
# =============================================================================

def reproduce_manuscript_split(
    df_inferred: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    low_yield_df = df_inferred[
        df_inferred["C2y"] <= THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    high_yield_df = df_inferred[
        df_inferred["C2y"] > THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    train_df, val_trap_df = train_test_split(
        low_yield_df,
        test_size=0.1,
        random_state=SEED,
    )

    train_df = train_df.reset_index(drop=True)
    val_trap_df = val_trap_df.reset_index(drop=True)
    high_yield_df = high_yield_df.reset_index(drop=True)

    train_df["split_type"] = "TRAIN"
    val_trap_df["split_type"] = "INT"
    high_yield_df["split_type"] = "EX"

    test_df = pd.concat(
        [
            high_yield_df,
            val_trap_df,
        ],
        axis=0,
    ).reset_index(drop=True)

    return train_df, val_trap_df, high_yield_df, test_df


def knn_mean_distance(
    train_array: np.ndarray,
    query_array: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    nbrs = NearestNeighbors(
        n_neighbors=k,
        metric="euclidean",
    )

    nbrs.fit(train_array)

    dists, _ = nbrs.kneighbors(query_array)

    return dists.mean(axis=1)


def train_self_knn_distance(
    train_array: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    nbrs = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
    )

    nbrs.fit(train_array)

    dists, _ = nbrs.kneighbors(train_array)

    return dists[:, 1:].mean(axis=1)


def build_overlap_records(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_low_df = test_df[
        test_df["C2y"] <= THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    test_high_df = test_df[
        test_df["C2y"] > THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    print_header("[Independent xi Overlap Analysis Dataset Summary]")
    print(f"Train low-yield samples   : {len(train_df)}")
    print(f"Test low-yield samples    : {len(test_low_df)}")
    print(f"Test high-yield samples   : {len(test_high_df)}")

    y_tr = train_df["C2y"].values.reshape(-1, 1)
    y_te_low = test_low_df["C2y"].values.reshape(-1, 1)
    y_te_high = test_high_df["C2y"].values.reshape(-1, 1)

    x_scaler = StandardScaler()

    x_tr = np.nan_to_num(
        train_df[FEATURE_COLS].values.astype(float)
    )

    x_te_low = np.nan_to_num(
        test_low_df[FEATURE_COLS].values.astype(float)
    )

    x_te_high = np.nan_to_num(
        test_high_df[FEATURE_COLS].values.astype(float)
    )

    x_tr_scaled = x_scaler.fit_transform(x_tr)
    x_te_low_scaled = x_scaler.transform(x_te_low)
    x_te_high_scaled = x_scaler.transform(x_te_high)

    xi_tr = train_df[XI_COLS].values.astype(float)
    xi_te_low = test_low_df[XI_COLS].values.astype(float)
    xi_te_high = test_high_df[XI_COLS].values.astype(float)

    d_train_yield = train_self_knn_distance(
        y_tr,
        k=K,
    )

    d_testlow_yield = knn_mean_distance(
        y_tr,
        y_te_low,
        k=K,
    )

    d_testhigh_yield = knn_mean_distance(
        y_tr,
        y_te_high,
        k=K,
    )

    d_train_input = train_self_knn_distance(
        x_tr_scaled,
        k=K,
    )

    d_testlow_input = knn_mean_distance(
        x_tr_scaled,
        x_te_low_scaled,
        k=K,
    )

    d_testhigh_input = knn_mean_distance(
        x_tr_scaled,
        x_te_high_scaled,
        k=K,
    )

    d_train_xi = train_self_knn_distance(
        xi_tr,
        k=K,
    )

    d_testlow_xi = knn_mean_distance(
        xi_tr,
        xi_te_low,
        k=K,
    )

    d_testhigh_xi = knn_mean_distance(
        xi_tr,
        xi_te_high,
        k=K,
    )

    records = []

    def append_records(space_name: str, values: np.ndarray, group_name: str) -> None:
        for value in values:
            records.append({
                "Space": space_name,
                "Group": group_name,
                "Mean_kNN_Distance": float(value),
            })

    append_records("Yield space", d_train_yield, "Train low-yield")
    append_records("Yield space", d_testlow_yield, "Test low-yield")
    append_records("Yield space", d_testhigh_yield, "Test high-yield")

    append_records("Input feature space", d_train_input, "Train low-yield")
    append_records("Input feature space", d_testlow_input, "Test low-yield")
    append_records("Input feature space", d_testhigh_input, "Test high-yield")

    append_records("Inferred reaction-depth space", d_train_xi, "Train low-yield")
    append_records("Inferred reaction-depth space", d_testlow_xi, "Test low-yield")
    append_records("Inferred reaction-depth space", d_testhigh_xi, "Test high-yield")

    df_overlap = pd.DataFrame(records)

    summary_df = (
        df_overlap
        .groupby(["Space", "Group"])["Mean_kNN_Distance"]
        .agg(
            mean="mean",
            std="std",
            median="median",
            q1=lambda x: np.percentile(x, 25),
            q3=lambda x: np.percentile(x, 75),
            min="min",
            max="max",
            count="count",
        )
        .reset_index()
    )

    summary_df["IQR"] = (
        summary_df["q3"]
        - summary_df["q1"]
    )

    space_baseline = {
        "Yield space": np.mean(d_train_yield),
        "Input feature space": np.mean(d_train_input),
        "Inferred reaction-depth space": np.mean(d_train_xi),
    }

    norm_records = []

    for _, row in df_overlap.iterrows():
        base = space_baseline[row["Space"]]

        norm_records.append({
            "Space": row["Space"],
            "Group": row["Group"],
            "Normalized_kNN_Distance": (
                row["Mean_kNN_Distance"] / base
                if base > 0
                else np.nan
            ),
        })

    df_overlap_norm = pd.DataFrame(norm_records)

    summary_norm_df = (
        df_overlap_norm
        .groupby(["Space", "Group"])["Normalized_kNN_Distance"]
        .agg(
            mean="mean",
            std="std",
            median="median",
            q1=lambda x: np.percentile(x, 25),
            q3=lambda x: np.percentile(x, 75),
            min="min",
            max="max",
            count="count",
        )
        .reset_index()
    )

    summary_norm_df["IQR"] = (
        summary_norm_df["q3"]
        - summary_norm_df["q1"]
    )

    return df_overlap, summary_df, df_overlap_norm, summary_norm_df


# =============================================================================
# Saving
# =============================================================================

def save_outputs(
    df_inferred: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    df_overlap: pd.DataFrame,
    summary_df: pd.DataFrame,
    df_overlap_norm: pd.DataFrame,
    summary_norm_df: pd.DataFrame,
) -> None:
    saved_files = []

    if SAVE_INFERRED_XI_TABLES:
        df_inferred.to_csv(
            INFERRED_XI_ALL_PATH,
            index=False,
        )
        train_df.to_csv(
            INFERRED_XI_TRAIN_PATH,
            index=False,
        )
        test_df.to_csv(
            INFERRED_XI_TEST_PATH,
            index=False,
        )

        saved_files.extend([
            INFERRED_XI_ALL_PATH,
            INFERRED_XI_TRAIN_PATH,
            INFERRED_XI_TEST_PATH,
        ])

    if SAVE_RAW_DISTANCE_TABLE:
        df_overlap.to_csv(
            RAW_DISTANCE_TABLE_PATH,
            index=False,
        )
        saved_files.append(RAW_DISTANCE_TABLE_PATH)

    if SAVE_RAW_DISTANCE_SUMMARY:
        summary_df.to_csv(
            RAW_DISTANCE_SUMMARY_PATH,
            index=False,
        )
        saved_files.append(RAW_DISTANCE_SUMMARY_PATH)

    if SAVE_NORMALIZED_DISTANCE_TABLE:
        df_overlap_norm.to_csv(
            NORMALIZED_DISTANCE_TABLE_PATH,
            index=False,
        )
        saved_files.append(NORMALIZED_DISTANCE_TABLE_PATH)

    if SAVE_NORMALIZED_DISTANCE_SUMMARY:
        summary_norm_df.to_csv(
            NORMALIZED_DISTANCE_SUMMARY_PATH,
            index=False,
        )
        saved_files.append(NORMALIZED_DISTANCE_SUMMARY_PATH)

    if SAVE_METADATA:
        metadata = {
            "description": (
                "Independent reaction-depth inference using NNLS from experimental "
                "inlet/outlet flows. Only observed carbon species were used for NNLS. "
                "Descriptors were loaded from fixed Materials Project descriptor snapshots."
            ),
            "data_path": path_to_str(DATA_PATH),
            "descriptor_snapshot": {
                "metal_descriptor_file": path_to_str(METAL_SNAPSHOT_PATH),
                "support_descriptor_file": path_to_str(SUPPORT_SNAPSHOT_PATH),
                "materials_project_api_called": False,
            },
            "reaction_set": {
                "selected_reactions": SELECTED_REACTIONS,
                "reaction_names": [REACTION_NAMES[i] for i in SELECTED_REACTIONS],
                "reaction_equations": [REACTION_EQUATIONS[i] for i in SELECTED_REACTIONS],
            },
            "species_order": SPECIES_NAMES,
            "observed_species_used_for_nnls": OBSERVED_SPECIES_NAMES,
            "unobserved_species_not_used_for_nnls": [
                "O2",
                "H2",
                "H2O",
            ],
            "split": {
                "split_basis": "Observed C2y(%)",
                "threshold_yield": THRESHOLD_YIELD,
                "train": "90% of low-yield data based on observed C2y",
                "interpolation_test": "10% of low-yield data based on observed C2y",
                "extrapolation_test": "all high-yield data based on observed C2y",
                "seed": SEED,
            },
            "knn_analysis": {
                "k": K,
                "metric": "Euclidean",
                "normalization": "divided by mean train self-kNN distance in each space",
                "spaces_computed": [
                    "Yield space",
                    "Input feature space",
                    "Inferred reaction-depth space",
                ],
                "spaces_plotted": [
                    "Yield space",
                    "Inferred reaction-depth space",
                ],
            },
            "saved_outputs": {
                "inferred_xi_tables_saved": SAVE_INFERRED_XI_TABLES,
                "raw_distance_table_saved": SAVE_RAW_DISTANCE_TABLE,
                "raw_distance_summary_saved": SAVE_RAW_DISTANCE_SUMMARY,
                "normalized_distance_table_saved": SAVE_NORMALIZED_DISTANCE_TABLE,
                "normalized_distance_summary_saved": SAVE_NORMALIZED_DISTANCE_SUMMARY,
                "figure_saved": SAVE_FIGURE,
                "normalized_distance_summary_csv": (
                    path_to_str(NORMALIZED_DISTANCE_SUMMARY_PATH)
                    if SAVE_NORMALIZED_DISTANCE_SUMMARY
                    else "Not saved"
                ),
                "metadata_json": path_to_str(METADATA_PATH),
                "figure_path": path_to_str(FIGURE_PATH) if SAVE_FIGURE else "Not saved",
            },
        }

        with open(
            METADATA_PATH,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        saved_files.append(METADATA_PATH)

    print("\nSaved files:")
    for file_path in saved_files:
        print(f" - {path_to_str(file_path)}")


# =============================================================================
# Plotting
# =============================================================================

def get_upper_limit(
    space_name: str,
    data_arrays: List[np.ndarray],
) -> float:
    all_vals = np.concatenate(data_arrays)

    if space_name == "Yield space":
        upper = np.max(all_vals)
    else:
        upper = np.percentile(
            all_vals,
            97.5,
        )

    return upper * 1.2


def plot_overlap_figure(
    df_overlap_norm: pd.DataFrame,
) -> None:
    configure_matplotlib_for_jpcl(font_size=12)

    spaces = [
        "Yield space",
        "Inferred reaction-depth space",
    ]

    groups = [
        "Train low-yield",
        "Test low-yield",
        "Test high-yield",
    ]

    group_labels = [
        "Train\nlow-yield",
        "Test\nlow-yield",
        "Test\nhigh-yield",
    ]

    group_colors = {
        "Train low-yield": "#4C78A8",
        "Test low-yield": "#9ECAE1",
        "Test high-yield": "#C44E52",
    }

    panel_labels = [
        "(a)",
        "(b)",
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.8, 4.8),
        dpi=300,
        sharey=False,
    )

    for ax, space, panel_label in zip(
        axes,
        spaces,
        panel_labels,
    ):
        sub = df_overlap_norm[
            df_overlap_norm["Space"] == space
        ]

        data = [
            sub[sub["Group"] == group]["Normalized_kNN_Distance"].values
            for group in groups
        ]

        positions = np.arange(1, 4)

        vp = ax.violinplot(
            data,
            positions=positions,
            widths=0.8,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )

        for i, body in enumerate(vp["bodies"]):
            body.set_facecolor(
                group_colors[groups[i]]
            )
            body.set_edgecolor("black")
            body.set_linewidth(0.7)
            body.set_alpha(0.25)

        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(
                color="black",
                linewidth=1.3,
            ),
            whiskerprops=dict(
                color="black",
                linewidth=0.9,
            ),
            capprops=dict(
                color="black",
                linewidth=0.9,
            ),
            boxprops=dict(
                color="black",
                linewidth=0.9,
            ),
        )

        for patch, group in zip(
            bp["boxes"],
            groups,
        ):
            patch.set_facecolor(
                group_colors[group]
            )
            patch.set_alpha(0.72)

        means = [
            np.mean(d)
            for d in data
        ]

        ax.scatter(
            positions,
            means,
            color="black",
            s=22,
            zorder=5,
        )

        ax.axhline(
            1.0,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
        )

        ax.set_title(
            panel_label,
            fontsize=16,
            fontweight="bold",
            pad=8,
        )

        ax.set_xticks(positions)

        ax.set_xticklabels(
            group_labels,
            fontsize=10,
        )

        ax.tick_params(
            axis="y",
            labelsize=10,
            top=True,
            right=True,
        )

        ax.set_ylabel(
            "Normalized mean kNN distance",
            fontsize=12,
        )

        ax.grid(False)

        y_upper = get_upper_limit(
            space,
            data,
        )

        if space == "Yield space":
            ax.set_ylim(
                -0.2,
                y_upper,
            )
        else:
            ax.set_ylim(
                0,
                y_upper,
            )

    plt.tight_layout()

    if SAVE_FIGURE:
        plt.savefig(
            FIGURE_PATH,
            dpi=300,
            bbox_inches="tight",
        )
        print(f"\nSaved figure: {path_to_str(FIGURE_PATH)}")

    plt.close(fig)


# =============================================================================
# Reporting
# =============================================================================

def print_initial_protocol() -> None:
    print("Independent reaction-depth inference and kNN overlap analysis")
    print(f"Project root : {ROOT}")
    print(f"Data path    : {path_to_str(DATA_PATH)}")
    print(f"Output dir   : {path_to_str(OUTPUT_DIR)}")
    print(f"Figure dir   : {path_to_str(FIGURE_DIR)}")

    print("\n[Output control]")
    print(f"SAVE_INFERRED_XI_TABLES           : {SAVE_INFERRED_XI_TABLES}")
    print(f"SAVE_RAW_DISTANCE_TABLE           : {SAVE_RAW_DISTANCE_TABLE}")
    print(f"SAVE_RAW_DISTANCE_SUMMARY         : {SAVE_RAW_DISTANCE_SUMMARY}")
    print(f"SAVE_NORMALIZED_DISTANCE_TABLE    : {SAVE_NORMALIZED_DISTANCE_TABLE}")
    print(f"SAVE_NORMALIZED_DISTANCE_SUMMARY  : {SAVE_NORMALIZED_DISTANCE_SUMMARY}")
    print(f"SAVE_METADATA                     : {SAVE_METADATA}")
    print(f"SAVE_FIGURE                       : {SAVE_FIGURE}")


def print_reaction_set() -> None:
    print_header("[Reaction set used for independent NNLS inference]")

    for reaction_idx in SELECTED_REACTIONS:
        print(
            f"{REACTION_NAMES[reaction_idx]:55s} | "
            f"{REACTION_EQUATIONS[reaction_idx]}"
        )

    print("\nObserved species used in NNLS:")
    print(OBSERVED_SPECIES_NAMES)


def print_inferred_xi_summary(df_inferred: pd.DataFrame) -> None:
    print_header("[Independent Reaction-Depth Inference Summary]")

    for col in XI_COLS:
        vals = df_inferred[col].values

        print(
            f"{col:12s} | "
            f"mean = {vals.mean():.4f} | "
            f"median = {np.median(vals):.4f} | "
            f"max = {vals.max():.4f}"
        )

    print("-" * 80)

    print(
        f"{'xi_residual_norm_observed_species':36s} | "
        f"mean = {df_inferred['xi_residual_norm_observed_species'].mean():.6f} | "
        f"median = {df_inferred['xi_residual_norm_observed_species'].median():.6f} | "
        f"max = {df_inferred['xi_residual_norm_observed_species'].max():.6f}"
    )

    print(
        f"{'xi_recon_error_observed_species':36s} | "
        f"mean = {df_inferred['xi_recon_error_observed_species'].mean():.6f} | "
        f"median = {df_inferred['xi_recon_error_observed_species'].median():.6f} | "
        f"max = {df_inferred['xi_recon_error_observed_species'].max():.6f}"
    )


def print_split_summary(
    train_df: pd.DataFrame,
    val_trap_df: pd.DataFrame,
    high_yield_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    print_header("[Split Summary]")

    print(f"Train size              : {len(train_df)}")
    print(f"Interpolation test size : {len(val_trap_df)}")
    print(f"High-yield test size    : {len(high_yield_df)}")
    print(f"Final test size         : {len(test_df)}")


def print_xi_summary_by_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    high_yield_df: pd.DataFrame,
) -> None:
    print_header("[Train/Test inferred xi summary]")

    for col in XI_COLS + ["xi_coupling_sum"]:
        tr_vals = train_df[col].values
        te_vals = test_df[col].values
        ex_vals = high_yield_df[col].values

        print(f"\n{col}")
        print(f"  Train mean     : {tr_vals.mean():.4f}")
        print(f"  Train median   : {np.median(tr_vals):.4f}")
        print(f"  Test mean      : {te_vals.mean():.4f}")
        print(f"  Test median    : {np.median(te_vals):.4f}")
        print(f"  EX mean        : {ex_vals.mean():.4f}")
        print(f"  EX median      : {np.median(ex_vals):.4f}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print_initial_protocol()

    print_reaction_set()

    metal_data_db, support_db = load_descriptor_snapshots()

    df = load_dataset(DATA_PATH)

    df_enhanced = add_descriptor_features(
        df=df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    df_inferred = infer_xi_for_all_samples(
        df_enhanced
    )

    print_inferred_xi_summary(
        df_inferred
    )

    train_df, val_trap_df, high_yield_df, test_df = reproduce_manuscript_split(
        df_inferred
    )

    print_split_summary(
        train_df=train_df,
        val_trap_df=val_trap_df,
        high_yield_df=high_yield_df,
        test_df=test_df,
    )

    print_xi_summary_by_split(
        train_df=train_df,
        test_df=test_df,
        high_yield_df=high_yield_df,
    )

    df_overlap, summary_df, df_overlap_norm, summary_norm_df = build_overlap_records(
        train_df=train_df,
        test_df=test_df,
    )

    print_header("[Raw Distance Summary: Inferred xi version]")
    print(summary_df.to_string(index=False))

    print_header("[Normalized Distance Summary: Inferred xi version]")
    print(summary_norm_df.to_string(index=False))

    save_outputs(
        df_inferred=df_inferred,
        train_df=train_df,
        test_df=test_df,
        df_overlap=df_overlap,
        summary_df=summary_df,
        df_overlap_norm=df_overlap_norm,
        summary_norm_df=summary_norm_df,
    )

    if SAVE_FIGURE:
        plot_overlap_figure(
            df_overlap_norm
        )


if __name__ == "__main__":
    main()