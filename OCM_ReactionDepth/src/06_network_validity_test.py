"""
NO-QP Fixed Hyperparameter Reaction-Depth Model
Network Validity Test
================================================

Descriptor snapshot fixed version.
BatchNorm removed.

Run from project root:
    python src/06_network_validity_test.py

Inputs:
    data/catalyst_data.csv
    data/MP_metal_descriptor_snapshot_FIXED.csv
    data/MP_support_descriptor_snapshot_FIXED.csv

Essential outputs:
    outputs/ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_NoBatchNorm_Combined_Summary.csv
    outputs/ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_NoBatchNorm_Combined_Metadata.json

Networks:
    1. CO2-assisted OCM-like network
    2. Fischer-Tropsch-like network

Protocol:
    - Observed C2y split
    - Fixed descriptor snapshot
    - No high-yield tuning
    - No L1 / No L2 / No Dropout / No BatchNorm
    - No carbon-balanced target reconstruction
    - Flow loss only on observed carbon species:
        CH4, CO, CO2, C2H6, C2H4

Species order:
    [CH4, O2, CO, CO2, C2H6, C2H4, H2, H2O]
"""

# =============================================================================
# Imports
# =============================================================================

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from scipy.stats import spearmanr


# =============================================================================
# Project paths
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "catalyst_data.csv"

METAL_SNAPSHOT_PATH = DATA_DIR / "MP_metal_descriptor_snapshot_FIXED.csv"
SUPPORT_SNAPSHOT_PATH = DATA_DIR / "MP_support_descriptor_snapshot_FIXED.csv"

FEATURE_MATRIX_PATH = OUTPUT_DIR / "NetworkValidity_FeatureMatrix_FIXED_DESCRIPTOR_VERSION.csv"
FEATURE_SCALER_PATH = OUTPUT_DIR / "NetworkValidity_FeatureScaler_FIXED_DESCRIPTOR_VERSION.json"

COMBINED_SUMMARY_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_"
      "NoBatchNorm_Combined_Summary.csv"
)

COMBINED_TOPK_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_"
      "NoBatchNorm_Combined_TopK.csv"
)

COMBINED_FINAL_PREDICTION_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_"
      "NoBatchNorm_Combined_FinalPredictions.csv"
)

COMBINED_METADATA_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_CO2Assisted_and_FT_Rxn0_4_FIXED_DESCRIPTOR_"
      "NoBatchNorm_Combined_Metadata.json"
)


def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

EPOCHS = 200
BATCH_SIZE = 64
HIDDEN_DIM = 256
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0

THRESHOLD_YIELD = 11.5
TOLERANCE = 1e-4
EPS = 1e-8

TOP_K_LIST = [10, 20, 50, 100, 200]
HIT_THRESHOLD = 15.0

DEVICE = torch.device("cpu")


# =============================================================================
# Output control
# =============================================================================

SAVE_FEATURE_SNAPSHOTS = False

SAVE_PER_NETWORK_SUMMARY = False
SAVE_PER_NETWORK_TOPK = False
SAVE_PER_NETWORK_FINAL_PREDICTIONS = False
SAVE_PER_NETWORK_METADATA = False
SAVE_PER_NETWORK_MODEL_STATE = False

SAVE_COMBINED_SUMMARY = True
SAVE_COMBINED_TOPK = False
SAVE_COMBINED_FINAL_PREDICTIONS = False
SAVE_COMBINED_METADATA = True


# =============================================================================
# Species index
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


# =============================================================================
# Reaction networks
# =============================================================================

NETWORKS = {
    "CO2_assisted_OCM_like_Rxn0_4": {
        "short_name": "CO2-assisted OCM-like",
        "reaction_names": [
            "Rxn 0: CO2-assisted OCM to ethane",
            "Rxn 1: Incomplete oxidation of methane to CO",
            "Rxn 2: Complete oxidation of methane",
            "Rxn 3: CO2-assisted oxidative dehydrogenation of ethane",
            "Rxn 4: Incomplete oxidation of ethylene to CO",
        ],
        "equations": [
            "2CH4 + CO2 -> C2H6 + CO + H2O",
            "2CH4 + 3O2 -> 2CO + 4H2O",
            "CH4 + 2O2 -> CO2 + 2H2O",
            "C2H6 + CO2 -> C2H4 + CO + H2O",
            "C2H4 + 2O2 -> 2CO + 2H2O",
        ],
        "S": np.array([
            [-2.0, -2.0, -1.0,  0.0,  0.0],
            [ 0.0, -3.0, -2.0,  0.0, -2.0],
            [ 1.0,  2.0,  0.0,  1.0,  2.0],
            [-1.0,  0.0,  1.0, -1.0,  0.0],
            [ 1.0,  0.0,  0.0, -1.0,  0.0],
            [ 0.0,  0.0,  0.0,  1.0, -1.0],
            [ 0.0,  0.0,  0.0,  0.0,  0.0],
            [ 1.0,  4.0,  2.0,  1.0,  2.0],
        ], dtype=np.float32),
    },

    "Fischer_Tropsch_like_Rxn0_4": {
        "short_name": "Fischer-Tropsch-like",
        "reaction_names": [
            "Rxn 0: Incomplete oxidation of methane to CO and H2",
            "Rxn 1: Complete oxidation of methane",
            "Rxn 2: Fischer-Tropsch synthesis to ethylene",
            "Rxn 3: Fischer-Tropsch synthesis to ethane",
            "Rxn 4: Incomplete oxidation of ethylene to CO",
        ],
        "equations": [
            "2CH4 + O2 -> 2CO + 4H2",
            "CH4 + 2O2 -> CO2 + 2H2O",
            "2CO + 4H2 -> C2H4 + 2H2O",
            "2CO + 5H2 -> C2H6 + 2H2O",
            "C2H4 + 2O2 -> 2CO + 2H2O",
        ],
        "S": np.array([
            [-2.0, -1.0,  0.0,  0.0,  0.0],
            [-1.0, -2.0,  0.0,  0.0, -2.0],
            [ 2.0,  0.0, -2.0, -2.0,  2.0],
            [ 0.0,  1.0,  0.0,  0.0,  0.0],
            [ 0.0,  0.0,  0.0,  1.0,  0.0],
            [ 0.0,  0.0,  1.0,  0.0, -1.0],
            [ 4.0,  0.0, -4.0, -5.0,  0.0],
            [ 0.0,  2.0,  2.0,  2.0,  2.0],
        ], dtype=np.float32),
    },
}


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

TARGET_COL = "C2y"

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


def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:
        print(f"Deterministic algorithms not fully enabled: {exc}")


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


def safe_filename(name: str) -> str:
    return (
        name
        .replace(" ", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )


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

    missing_raw_cols = [
        col for col in REQUIRED_RAW_COLS
        if col not in df.columns
    ]

    if missing_raw_cols:
        raise ValueError(f"Missing raw columns: {missing_raw_cols}")

    print("\n[Dataset loaded]")
    print(f"Data path : {path_to_str(data_path)}")
    print(f"Rows      : {len(df)}")
    print(f"Columns   : {len(df.columns)}")

    return df


def check_feature_columns(df: pd.DataFrame) -> None:
    required_cols = FEATURE_COLS + [
        TARGET_COL,
        "CH4_conv",
        "COy",
        "CO2y",
        "C2H6y",
        "C2H4y",
    ]

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing columns after descriptor generation: {missing_cols}")


def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    low_yield_df = df[
        df[TARGET_COL] <= THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    high_yield_df = df[
        df[TARGET_COL] > THRESHOLD_YIELD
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
        [
            high_yield_df,
            int_df,
        ],
        axis=0,
    ).reset_index(drop=True)

    print("\n[Data Split: based on observed C2y]")
    print(f"Low-yield total      : {len(low_yield_df)}")
    print(f"Train                : {len(train_df)}")
    print(f"Interpolation test   : {len(int_df)}")
    print(f"Extrapolation test   : {len(high_yield_df)}")
    print(f"Final test total     : {len(test_df)}")

    print("\n[Observed C2y ranges]")
    print(f"Train observed C2y range : {train_df[TARGET_COL].min():.3f} - {train_df[TARGET_COL].max():.3f}")
    print(f"INT observed C2y range   : {int_df[TARGET_COL].min():.3f} - {int_df[TARGET_COL].max():.3f}")
    print(f"EX observed C2y range    : {high_yield_df[TARGET_COL].min():.3f} - {high_yield_df[TARGET_COL].max():.3f}")

    return train_df, int_df, high_yield_df, test_df


def build_inlet_outlet_vectors_from_observed_data(
    row: pd.Series,
) -> Tuple[List[float], List[float], Dict[str, float]]:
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

    n_in_vec = [
        ch4_in,
        o2_in,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    n_out_vec = [
        ch4_out,
        0.0,
        co_out,
        co2_out,
        c2h6_out,
        c2h4_out,
        0.0,
        0.0,
    ]

    carbon_out = (
        ch4_out
        + co_out
        + co2_out
        + 2.0 * c2h6_out
        + 2.0 * c2h4_out
    )

    carbon_balance_error = (
        abs(carbon_out - ch4_in)
        / (ch4_in + EPS)
    ) * 100.0

    observed_c2y_from_flow = (
        2.0 * c2h6_out
        + 2.0 * c2h4_out
    ) / (ch4_in + EPS) * 100.0

    diagnostics = {
        "carbon_balance_error_from_observed_data": carbon_balance_error,
        "Observed C2y from flow (%)": observed_c2y_from_flow,
    }

    return n_in_vec, n_out_vec, diagnostics


def prepare_dataset_tensors(
    data_df: pd.DataFrame,
    scaler: StandardScaler,
    fit: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]:
    x_raw = data_df[FEATURE_COLS].values.astype(np.float32)
    x_raw = np.nan_to_num(x_raw)

    x_scaled = (
        scaler.fit_transform(x_raw)
        if fit
        else scaler.transform(x_raw)
    )

    n_in_list = []
    n_out_list = []
    diag_rows = []

    for _, row in data_df.iterrows():
        n_in_vec, n_out_vec, diagnostics = build_inlet_outlet_vectors_from_observed_data(row)

        n_in_list.append(n_in_vec)
        n_out_list.append(n_out_vec)
        diag_rows.append(diagnostics)

    diag_df = pd.DataFrame(diag_rows)

    return (
        torch.tensor(x_scaled, dtype=torch.float32),
        torch.tensor(n_in_list, dtype=torch.float32),
        torch.tensor(n_out_list, dtype=torch.float32),
        diag_df,
    )


def save_feature_snapshots(
    df_enhanced: pd.DataFrame,
    scaler: StandardScaler,
) -> None:
    df_enhanced[FEATURE_COLS].to_csv(
        FEATURE_MATRIX_PATH,
        index=False,
    )

    scaler_params = {
        "feature_cols": FEATURE_COLS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }

    with open(
        FEATURE_SCALER_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            scaler_params,
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# Model
# =============================================================================

class ReactionExtentNeuralNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_reactions: int,
        s_tensor: torch.Tensor,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()

        self.register_buffer("S", s_tensor)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
        )

        self.fc_alpha = nn.Linear(hidden_dim, 1)
        self.fc_p = nn.Linear(hidden_dim, num_reactions)

        nn.init.constant_(
            self.fc_alpha.bias,
            2.0,
        )

    def forward(
        self,
        x: torch.Tensor,
        n_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)

        alpha = F.softplus(
            self.fc_alpha(h)
        )

        p = F.softmax(
            self.fc_p(h),
            dim=1,
        )

        xi_star = alpha * p

        n_out_phys = (
            n_in
            + torch.matmul(
                xi_star,
                self.S.t(),
            )
        )

        return n_out_phys, xi_star


def compute_physics_informed_loss(
    pred_flow: torch.Tensor,
    target_flow: torch.Tensor,
    std_tensor: torch.Tensor,
) -> torch.Tensor:
    diff = (
        pred_flow
        - target_flow
    ) / std_tensor

    mse = diff ** 2

    weights = torch.zeros_like(mse)

    weights[:, OBSERVED_SPECIES_IDX] = 1.0
    weights[:, [IDX_C2H6, IDX_C2H4]] *= 5.0

    return (
        mse * weights
    ).mean()


# =============================================================================
# Training and evaluation
# =============================================================================

def train_network_model(
    model: nn.Module,
    train_loader: DataLoader,
    std_tensor: torch.Tensor,
) -> nn.Module:
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    print("\nTraining started...")

    for epoch in range(EPOCHS):
        model.train()

        running_total_loss = 0.0

        for bx, bin_n, bout in train_loader:
            bx = bx.to(DEVICE)
            bin_n = bin_n.to(DEVICE)
            bout = bout.to(DEVICE)

            optimizer.zero_grad()

            pred_flow, _ = model(
                bx,
                bin_n,
            )

            total_loss = compute_physics_informed_loss(
                pred_flow=pred_flow,
                target_flow=bout,
                std_tensor=std_tensor,
            )

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            running_total_loss += total_loss.item() * bx.size(0)

        scheduler.step()

        if (epoch + 1) % 20 == 0:
            epoch_total_loss = (
                running_total_loss
                / len(train_loader.dataset)
            )

            print(
                f"Epoch {epoch+1:3d}/{EPOCHS} | "
                f"Loss={epoch_total_loss:.4f}"
            )

    return model


def evaluate_network_model(
    model: nn.Module,
    test_loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    predicted_c2y_list = []
    pred_flow_all = []
    xi_pred_all = []

    with torch.no_grad():
        for bx, bin_n, _ in test_loader:
            bx = bx.to(DEVICE)
            bin_n = bin_n.to(DEVICE)

            pred_flow, xi_star = model(
                bx,
                bin_n,
            )

            ch4_in = bin_n[:, IDX_CH4:IDX_CH4 + 1] + EPS

            carbon_factor = torch.tensor(
                [1, 1, 1, 1, 2, 2, 1, 1],
                device=DEVICE,
                dtype=torch.float32,
            )

            pred_yield_vec = (
                pred_flow
                * carbon_factor
                / ch4_in
            ) * 100.0

            pred_c2y = (
                pred_yield_vec[:, IDX_C2H6]
                + pred_yield_vec[:, IDX_C2H4]
            )

            predicted_c2y_list.extend(
                pred_c2y.cpu().numpy()
            )

            pred_flow_all.append(
                pred_flow.cpu().numpy()
            )

            xi_pred_all.append(
                xi_star.cpu().numpy()
            )

    predicted_c2y = np.array(predicted_c2y_list)

    pred_flow_all = np.concatenate(
        pred_flow_all,
        axis=0,
    )

    xi_pred_all = np.concatenate(
        xi_pred_all,
        axis=0,
    )

    return predicted_c2y, pred_flow_all, xi_pred_all


def compute_violation_metrics(
    pred_ex_flow: np.ndarray,
) -> Dict[str, object]:
    negative_mask_all = pred_ex_flow < -TOLERANCE
    is_violated_all = negative_mask_all.any(axis=1)

    species_violation_counts = negative_mask_all.sum(axis=0)

    negative_mask_observed_species = (
        pred_ex_flow[:, OBSERVED_SPECIES_IDX]
        < -TOLERANCE
    )

    is_violated_observed_species = (
        negative_mask_observed_species.any(axis=1)
    )

    return {
        "all_species_violation_rate": is_violated_all.mean() * 100.0,
        "all_species_violated_count": int(is_violated_all.sum()),
        "species_violation_counts": species_violation_counts,
        "observed_species_violation_rate": is_violated_observed_species.mean() * 100.0,
        "observed_species_violated_count": int(is_violated_observed_species.sum()),
        "o2_violation_rate": (pred_ex_flow[:, IDX_O2] < -TOLERANCE).mean() * 100.0,
        "h2_violation_rate": (pred_ex_flow[:, IDX_H2] < -TOLERANCE).mean() * 100.0,
        "h2o_violation_rate": (pred_ex_flow[:, IDX_H2O] < -TOLERANCE).mean() * 100.0,
        "co2_violation_rate": (pred_ex_flow[:, IDX_CO2] < -TOLERANCE).mean() * 100.0,
    }


def compute_carbon_metrics(
    pred_ex_flow: np.ndarray,
    true_ex_flow: np.ndarray,
    nin_ex_flow: np.ndarray,
) -> Dict[str, float]:
    carbon_in = nin_ex_flow[:, IDX_CH4]

    carbon_out_pred = (
        pred_ex_flow[:, IDX_CH4]
        + pred_ex_flow[:, IDX_CO]
        + pred_ex_flow[:, IDX_CO2]
        + 2.0 * pred_ex_flow[:, IDX_C2H6]
        + 2.0 * pred_ex_flow[:, IDX_C2H4]
    )

    carbon_out_observed_target = (
        true_ex_flow[:, IDX_CH4]
        + true_ex_flow[:, IDX_CO]
        + true_ex_flow[:, IDX_CO2]
        + 2.0 * true_ex_flow[:, IDX_C2H6]
        + 2.0 * true_ex_flow[:, IDX_C2H4]
    )

    carbon_balance_error_pred = (
        np.abs(carbon_out_pred - carbon_in)
        / (carbon_in + EPS)
    ) * 100.0

    carbon_balance_error_observed_target = (
        np.abs(carbon_out_observed_target - carbon_in)
        / (carbon_in + EPS)
    ) * 100.0

    return {
        "mean_carbon_balance_error_pred": carbon_balance_error_pred.mean(),
        "max_carbon_balance_error_pred": carbon_balance_error_pred.max(),
        "mean_carbon_balance_error_observed_target": carbon_balance_error_observed_target.mean(),
        "max_carbon_balance_error_observed_target": carbon_balance_error_observed_target.max(),
    }


def build_topk_dataframe(
    network_name: str,
    test_df: pd.DataFrame,
    mask_ex: np.ndarray,
    y_ex_t: np.ndarray,
    y_ex_p: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ex_screen_df = test_df.loc[mask_ex].copy().reset_index(drop=True)

    ex_screen_df["Network"] = network_name
    ex_screen_df["Observed C2y (%)"] = y_ex_t
    ex_screen_df["Predicted C2y (%)"] = y_ex_p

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

    baseline_success_rate = (
        ex_screen_df["Observed C2y (%)"] >= HIT_THRESHOLD
    ).mean()

    topk_rows = []

    for k in TOP_K_LIST:
        k_eff = min(k, len(ex_screen_df))

        topk_df = ex_screen_df.head(k_eff)

        hit_rate = (
            topk_df["Observed C2y (%)"] >= HIT_THRESHOLD
        ).mean()

        enrichment_factor = (
            hit_rate / baseline_success_rate
            if baseline_success_rate > 0
            else np.nan
        )

        topk_rows.append({
            "Network": network_name,
            "Top-K": k_eff,
            "Mean observed C2y (%)": topk_df["Observed C2y (%)"].mean(),
            "Median observed C2y (%)": topk_df["Observed C2y (%)"].median(),
            "Max observed C2y (%)": topk_df["Observed C2y (%)"].max(),
            "Mean predicted C2y (%)": topk_df["Predicted C2y (%)"].mean(),
            "MAE within Top-K vs observed C2y": topk_df["Absolute error vs observed C2y"].mean(),
            f"Hit rate observed C2y >= {HIT_THRESHOLD} (%)": hit_rate * 100.0,
            "Baseline hit rate in EX pool (%)": baseline_success_rate * 100.0,
            "Enrichment factor": enrichment_factor,
        })

    topk_result_df = pd.DataFrame(topk_rows)

    return topk_result_df, ex_screen_df


def build_final_prediction_dataframe(
    network_name: str,
    test_df: pd.DataFrame,
    observed_c2y: np.ndarray,
    predicted_c2y: np.ndarray,
    pred_flow_all: np.ndarray,
    xi_pred_all: np.ndarray,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
    reaction_names: List[str],
) -> pd.DataFrame:
    final_prediction_df = test_df.copy()

    final_prediction_df["Network"] = network_name
    final_prediction_df["Observed C2y (%)"] = observed_c2y
    final_prediction_df["Predicted C2y (%)"] = predicted_c2y
    final_prediction_df["Predicted - Observed C2y (%)"] = (
        predicted_c2y
        - observed_c2y
    )

    final_prediction_df["Absolute error vs observed C2y"] = np.abs(
        final_prediction_df["Predicted - Observed C2y (%)"]
    )

    final_prediction_df["is_interpolation_by_observed_split"] = mask_int
    final_prediction_df["is_extrapolation_by_observed_split"] = mask_ex

    for i, species in enumerate(SPECIES_NAMES):
        final_prediction_df[f"Predicted {species} flow"] = pred_flow_all[:, i]

    for local_idx, reaction_name in enumerate(reaction_names):
        final_prediction_df[f"Predicted xi {reaction_name}"] = xi_pred_all[:, local_idx]

    return final_prediction_df


def train_and_evaluate_network(
    network_name: str,
    network_info: Dict[str, object],
    train_loader: DataLoader,
    test_loader: DataLoader,
    test_df: pd.DataFrame,
    nout_te: torch.Tensor,
    nin_te: torch.Tensor,
    std_tensor: torch.Tensor,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    print_header(f"[NETWORK] {network_name}", width=100)

    set_random_seed(SEED)

    s_sub = network_info["S"]
    reaction_names = network_info["reaction_names"]
    equations = network_info["equations"]

    s_tensor = torch.tensor(
        s_sub,
        dtype=torch.float32,
    ).to(DEVICE)

    print("\nSelected reactions:")
    for reaction_name, equation in zip(reaction_names, equations):
        print(f"  - {reaction_name} | {equation}")

    model = ReactionExtentNeuralNetwork(
        input_dim=len(FEATURE_COLS),
        num_reactions=s_sub.shape[1],
        s_tensor=s_tensor,
        hidden_dim=HIDDEN_DIM,
    ).to(DEVICE)

    model = train_network_model(
        model=model,
        train_loader=train_loader,
        std_tensor=std_tensor,
    )

    predicted_c2y, pred_flow_all, xi_pred_all = evaluate_network_model(
        model=model,
        test_loader=test_loader,
    )

    observed_c2y = test_df[TARGET_COL].values.astype(np.float32)

    split_type_array = test_df["split_type"].values

    mask_ex = split_type_array == "EX"
    mask_int = split_type_array == "INT"

    y_int_t = observed_c2y[mask_int]
    y_int_p = predicted_c2y[mask_int]

    y_ex_t = observed_c2y[mask_ex]
    y_ex_p = predicted_c2y[mask_ex]

    mae_int = safe_mae(y_int_t, y_int_p)
    spearman_int = safe_spearman(y_int_t, y_int_p)

    mae_ex = safe_mae(y_ex_t, y_ex_p)
    spearman_ex = safe_spearman(y_ex_t, y_ex_p)

    pred_ex_flow = pred_flow_all[mask_ex]

    violation_metrics = compute_violation_metrics(
        pred_ex_flow
    )

    true_ex_flow = nout_te.cpu().numpy()[mask_ex]
    nin_ex_flow = nin_te.cpu().numpy()[mask_ex]

    carbon_metrics = compute_carbon_metrics(
        pred_ex_flow=pred_ex_flow,
        true_ex_flow=true_ex_flow,
        nin_ex_flow=nin_ex_flow,
    )

    topk_result_df, _ = build_topk_dataframe(
        network_name=network_name,
        test_df=test_df,
        mask_ex=mask_ex,
        y_ex_t=y_ex_t,
        y_ex_p=y_ex_p,
    )

    final_prediction_df = build_final_prediction_dataframe(
        network_name=network_name,
        test_df=test_df,
        observed_c2y=observed_c2y,
        predicted_c2y=predicted_c2y,
        pred_flow_all=pred_flow_all,
        xi_pred_all=xi_pred_all,
        mask_int=mask_int,
        mask_ex=mask_ex,
        reaction_names=reaction_names,
    )

    species_violation_counts = violation_metrics["species_violation_counts"]

    summary = {
        "Network": network_name,
        "Network short name": network_info.get("short_name", network_name),
        "Num reactions": s_sub.shape[1],
        "Reaction names": " | ".join(reaction_names),
        "Equations": " | ".join(equations),

        "MAE (INT, observed C2y)": mae_int,
        "rho (INT, observed C2y)": spearman_int,
        "MAE (EX, observed C2y)": mae_ex,
        "rho (EX, observed C2y)": spearman_ex,

        "All-species violation rate (EX, %)": violation_metrics["all_species_violation_rate"],
        "All-species violated count (EX)": violation_metrics["all_species_violated_count"],
        "Observed-species violation rate (EX, %)": violation_metrics["observed_species_violation_rate"],
        "Observed-species violated count (EX)": violation_metrics["observed_species_violated_count"],

        "O2-only violation rate (EX, %)": violation_metrics["o2_violation_rate"],
        "H2-only violation rate (EX, %)": violation_metrics["h2_violation_rate"],
        "H2O-only violation rate (EX, %)": violation_metrics["h2o_violation_rate"],
        "CO2-only violation rate (EX, %)": violation_metrics["co2_violation_rate"],

        "CH4 violation count": int(species_violation_counts[IDX_CH4]),
        "O2 violation count": int(species_violation_counts[IDX_O2]),
        "CO violation count": int(species_violation_counts[IDX_CO]),
        "CO2 violation count": int(species_violation_counts[IDX_CO2]),
        "C2H6 violation count": int(species_violation_counts[IDX_C2H6]),
        "C2H4 violation count": int(species_violation_counts[IDX_C2H4]),
        "H2 violation count": int(species_violation_counts[IDX_H2]),
        "H2O violation count": int(species_violation_counts[IDX_H2O]),

        "Mean C-balance err pred (EX, %)": carbon_metrics["mean_carbon_balance_error_pred"],
        "Max C-balance err pred (EX, %)": carbon_metrics["max_carbon_balance_error_pred"],
        "Mean C-balance err observed target (EX, %)": carbon_metrics["mean_carbon_balance_error_observed_target"],
        "Max C-balance err observed target (EX, %)": carbon_metrics["max_carbon_balance_error_observed_target"],

        "Metal descriptor snapshot": path_to_str(METAL_SNAPSHOT_PATH),
        "Support descriptor snapshot": path_to_str(SUPPORT_SNAPSHOT_PATH),

        "HIDDEN_DIM": HIDDEN_DIM,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "EPOCHS": EPOCHS,
        "BATCH_SIZE": BATCH_SIZE,
        "SEED": SEED,
        "BatchNorm": False,
        "Dropout": False,
        "L1 regularization": False,
        "L2 regularization": False,
    }

    print("\n[Prediction metrics vs observed C2y]")
    print(f"Spearman (INT)        : {spearman_int:.4f}")
    print(f"MAE (INT)             : {mae_int:.4f}")
    print(f"Spearman (EX)         : {spearman_ex:.4f}")
    print(f"MAE (EX)              : {mae_ex:.4f}")

    print("\n[Violation metrics: EX]")
    print(f"All-species violation rate      : {violation_metrics['all_species_violation_rate']:.2f}%")
    print(f"All-species violated count      : {violation_metrics['all_species_violated_count']}")
    print(f"Observed-species violation rate : {violation_metrics['observed_species_violation_rate']:.2f}%")
    print(f"Observed-species violated count : {violation_metrics['observed_species_violated_count']}")
    print(f"O2-only violation rate          : {violation_metrics['o2_violation_rate']:.2f}%")
    print(f"H2-only violation rate          : {violation_metrics['h2_violation_rate']:.2f}%")
    print(f"H2O-only violation rate         : {violation_metrics['h2o_violation_rate']:.2f}%")
    print(f"CO2-only violation rate         : {violation_metrics['co2_violation_rate']:.2f}%")

    print("\nSpecies violation counts:")
    for species, value in zip(SPECIES_NAMES, species_violation_counts):
        print(f"{species:5s}: {int(value)}")

    print("\n[Carbon balance error: EX]")
    print(f"Mean C-balance err (pred, EX)            : {carbon_metrics['mean_carbon_balance_error_pred']:.8f}%")
    print(f"Max  C-balance err (pred, EX)            : {carbon_metrics['max_carbon_balance_error_pred']:.8f}%")
    print(f"Mean C-balance err (observed target, EX) : {carbon_metrics['mean_carbon_balance_error_observed_target']:.8f}%")
    print(f"Max  C-balance err (observed target, EX) : {carbon_metrics['max_carbon_balance_error_observed_target']:.8f}%")

    print("\n[Top-K Catalyst Screening: observed C2y]")
    print(topk_result_df.to_string(index=False))

    safe_name = safe_filename(network_name)

    if SAVE_PER_NETWORK_SUMMARY:
        pd.DataFrame([summary]).to_csv(
            OUTPUT_DIR / f"ReactionDepth_{safe_name}_FIXED_DESCRIPTOR_NoBatchNorm_Summary.csv",
            index=False,
        )

    if SAVE_PER_NETWORK_TOPK:
        topk_result_df.to_csv(
            OUTPUT_DIR / f"ReactionDepth_{safe_name}_FIXED_DESCRIPTOR_NoBatchNorm_TopK.csv",
            index=False,
        )

    if SAVE_PER_NETWORK_FINAL_PREDICTIONS:
        final_prediction_df.to_csv(
            OUTPUT_DIR / f"ReactionDepth_{safe_name}_FIXED_DESCRIPTOR_NoBatchNorm_FinalPredictions.csv",
            index=False,
        )

    if SAVE_PER_NETWORK_METADATA:
        metadata = {
            "network": network_name,
            "network_short_name": network_info.get("short_name", network_name),
            "reaction_names": reaction_names,
            "equations": equations,
            "species_order": SPECIES_NAMES,
            "observed_species_used_for_loss": OBSERVED_SPECIES_NAMES,
            "unobserved_species_not_directly_fitted": [
                "O2",
                "H2",
                "H2O",
            ],
            "descriptor_snapshot": {
                "metal_descriptor_file": path_to_str(METAL_SNAPSHOT_PATH),
                "support_descriptor_file": path_to_str(SUPPORT_SNAPSHOT_PATH),
                "feature_matrix_file": path_to_str(FEATURE_MATRIX_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
                "feature_scaler_file": path_to_str(FEATURE_SCALER_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
                "materials_project_api_called": False,
            },
            "protocol": {
                "model": "NO-QP fixed-hyperparameter reaction-depth model",
                "split_basis": "Observed C2y(%)",
                "training_target": "Outlet flow derived from observed conversion/yields",
                "evaluation_target": "Observed C2y(%)",
                "prediction_output": "Predicted C2y(%)",
                "target_carbon_balance_correction": False,
                "threshold_yield": THRESHOLD_YIELD,
                "train": "90% of low-yield data based on observed C2y",
                "interpolation_test": "10% of low-yield data based on observed C2y",
                "extrapolation_test": "all high-yield data based on observed C2y",
                "no_high_yield_tuning": True,
                "seed": SEED,
                "l1_regularization": False,
                "l2_regularization": False,
                "dropout": False,
                "batch_norm": False,
            },
            "fixed_hyperparameters": {
                "HIDDEN_DIM": HIDDEN_DIM,
                "LEARNING_RATE": LEARNING_RATE,
                "WEIGHT_DECAY": WEIGHT_DECAY,
                "EPOCHS": EPOCHS,
                "BATCH_SIZE": BATCH_SIZE,
            },
        }

        with open(
            OUTPUT_DIR / f"ReactionDepth_{safe_name}_FIXED_DESCRIPTOR_NoBatchNorm_Metadata.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

    if SAVE_PER_NETWORK_MODEL_STATE:
        torch.save(
            model.state_dict(),
            OUTPUT_DIR / f"ReactionDepth_{safe_name}_FIXED_DESCRIPTOR_NoBatchNorm_ModelState.pt",
        )

    return summary, topk_result_df, final_prediction_df


# =============================================================================
# Combined saving
# =============================================================================

def save_combined_outputs(
    summary_all_df: pd.DataFrame,
    topk_all_df: pd.DataFrame,
    pred_all_df: pd.DataFrame,
) -> None:
    saved_files = []

    if SAVE_COMBINED_SUMMARY:
        summary_all_df.to_csv(
            COMBINED_SUMMARY_PATH,
            index=False,
        )
        saved_files.append(COMBINED_SUMMARY_PATH)

    if SAVE_COMBINED_TOPK:
        topk_all_df.to_csv(
            COMBINED_TOPK_PATH,
            index=False,
        )
        saved_files.append(COMBINED_TOPK_PATH)

    if SAVE_COMBINED_FINAL_PREDICTIONS:
        pred_all_df.to_csv(
            COMBINED_FINAL_PREDICTION_PATH,
            index=False,
        )
        saved_files.append(COMBINED_FINAL_PREDICTION_PATH)

    if SAVE_COMBINED_METADATA:
        combined_metadata = {
            "description": (
                "Network validity test using fixed descriptor snapshots and "
                "NO-QP reaction-depth model without BatchNorm, dropout, L1, or L2."
            ),
            "data_path": path_to_str(DATA_PATH),
            "networks": {
                name: {
                    "short_name": info.get("short_name", name),
                    "reaction_names": info["reaction_names"],
                    "equations": info["equations"],
                }
                for name, info in NETWORKS.items()
            },
            "descriptor_snapshot": {
                "metal_descriptor_file": path_to_str(METAL_SNAPSHOT_PATH),
                "support_descriptor_file": path_to_str(SUPPORT_SNAPSHOT_PATH),
                "feature_matrix_file": path_to_str(FEATURE_MATRIX_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
                "feature_scaler_file": path_to_str(FEATURE_SCALER_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
                "materials_project_api_called": False,
            },
            "protocol": {
                "split_basis": "Observed C2y(%)",
                "threshold_yield": THRESHOLD_YIELD,
                "no_high_yield_tuning": True,
                "target_carbon_balance_correction": False,
                "loss_species": OBSERVED_SPECIES_NAMES,
                "batch_norm": False,
                "dropout": False,
                "l1_regularization": False,
                "l2_regularization": False,
                "seed": SEED,
            },
            "fixed_hyperparameters": {
                "HIDDEN_DIM": HIDDEN_DIM,
                "LEARNING_RATE": LEARNING_RATE,
                "WEIGHT_DECAY": WEIGHT_DECAY,
                "EPOCHS": EPOCHS,
                "BATCH_SIZE": BATCH_SIZE,
            },
            "saved_outputs": {
                "combined_summary": path_to_str(COMBINED_SUMMARY_PATH) if SAVE_COMBINED_SUMMARY else "Not saved",
                "combined_topk": path_to_str(COMBINED_TOPK_PATH) if SAVE_COMBINED_TOPK else "Not saved",
                "combined_final_predictions": path_to_str(COMBINED_FINAL_PREDICTION_PATH) if SAVE_COMBINED_FINAL_PREDICTIONS else "Not saved",
                "combined_metadata": path_to_str(COMBINED_METADATA_PATH),
                "feature_snapshots_saved": SAVE_FEATURE_SNAPSHOTS,
                "per_network_summary_saved": SAVE_PER_NETWORK_SUMMARY,
                "per_network_topk_saved": SAVE_PER_NETWORK_TOPK,
                "per_network_final_predictions_saved": SAVE_PER_NETWORK_FINAL_PREDICTIONS,
                "per_network_metadata_saved": SAVE_PER_NETWORK_METADATA,
                "per_network_model_state_saved": SAVE_PER_NETWORK_MODEL_STATE,
            },
        }

        with open(
            COMBINED_METADATA_PATH,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                combined_metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        saved_files.append(COMBINED_METADATA_PATH)

    print("\nSaved:")
    for file_path in saved_files:
        print(f" - {path_to_str(file_path)}")


# =============================================================================
# Reporting
# =============================================================================

def print_initial_protocol() -> None:
    print(f"Project root : {ROOT}")
    print(f"Data path    : {path_to_str(DATA_PATH)}")
    print(f"Output dir   : {path_to_str(OUTPUT_DIR)}")
    print(f"Device       : {DEVICE}")

    print("\n[Fixed hyperparameters]")
    print(f"HIDDEN_DIM    : {HIDDEN_DIM}")
    print(f"LEARNING_RATE : {LEARNING_RATE}")
    print(f"WEIGHT_DECAY  : {WEIGHT_DECAY}")
    print(f"EPOCHS        : {EPOCHS}")
    print(f"BATCH_SIZE    : {BATCH_SIZE}")

    print("\n[Evaluation protocol]")
    print("Split basis       : Observed C2y(%)")
    print("Training target   : outlet flow derived from observed conversion/yields")
    print("Evaluation target : Observed C2y(%)")
    print("Prediction output : Predicted C2y(%)")
    print("Target C-balance correction : not used")
    print("Loss species      : CH4, CO, CO2, C2H6, C2H4 only")
    print("BatchNorm         : not used")
    print("Descriptor source : fixed snapshot")

    print("\n[Output control]")
    print(f"SAVE_FEATURE_SNAPSHOTS             : {SAVE_FEATURE_SNAPSHOTS}")
    print(f"SAVE_PER_NETWORK_SUMMARY           : {SAVE_PER_NETWORK_SUMMARY}")
    print(f"SAVE_PER_NETWORK_TOPK              : {SAVE_PER_NETWORK_TOPK}")
    print(f"SAVE_PER_NETWORK_FINAL_PREDICTIONS : {SAVE_PER_NETWORK_FINAL_PREDICTIONS}")
    print(f"SAVE_PER_NETWORK_METADATA          : {SAVE_PER_NETWORK_METADATA}")
    print(f"SAVE_PER_NETWORK_MODEL_STATE       : {SAVE_PER_NETWORK_MODEL_STATE}")
    print(f"SAVE_COMBINED_SUMMARY              : {SAVE_COMBINED_SUMMARY}")
    print(f"SAVE_COMBINED_TOPK                 : {SAVE_COMBINED_TOPK}")
    print(f"SAVE_COMBINED_FINAL_PREDICTIONS    : {SAVE_COMBINED_FINAL_PREDICTIONS}")
    print(f"SAVE_COMBINED_METADATA             : {SAVE_COMBINED_METADATA}")


def print_networks() -> None:
    print("\n[Network experiments]")

    for network_name, info in NETWORKS.items():
        print(f"{network_name}: {len(info['reaction_names'])} reactions")

        for reaction_name, equation in zip(info["reaction_names"], info["equations"]):
            print(f"  - {reaction_name} | {equation}")


def print_combined_summary(summary_all_df: pd.DataFrame) -> None:
    print("\n" + "=" * 120)
    print("[COMBINED SUMMARY: CO2-assisted and FT-like networks | Rxn 0–4]")
    print("=" * 120)

    display_cols = [
        "Network",
        "Network short name",
        "Num reactions",
        "rho (INT, observed C2y)",
        "MAE (INT, observed C2y)",
        "rho (EX, observed C2y)",
        "MAE (EX, observed C2y)",
        "All-species violation rate (EX, %)",
        "Observed-species violation rate (EX, %)",
        "O2-only violation rate (EX, %)",
        "H2-only violation rate (EX, %)",
        "H2O-only violation rate (EX, %)",
        "CO2-only violation rate (EX, %)",
        "CH4 violation count",
        "O2 violation count",
        "CO violation count",
        "CO2 violation count",
        "C2H6 violation count",
        "C2H4 violation count",
        "H2 violation count",
        "H2O violation count",
    ]

    display_cols = [
        col for col in display_cols
        if col in summary_all_df.columns
    ]

    print(
        summary_all_df[display_cols]
        .sort_values(["Network"])
        .to_string(index=False)
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print_initial_protocol()
    print_networks()

    set_random_seed(SEED)

    metal_data_db, support_db = load_descriptor_snapshots()

    df = load_dataset(DATA_PATH)

    df_enhanced = add_descriptor_features(
        df=df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    check_feature_columns(df_enhanced)

    train_df, int_df, high_yield_df, test_df = split_dataset(
        df_enhanced
    )

    scaler = StandardScaler()

    x_tr, nin_tr, nout_tr, train_diag_df = prepare_dataset_tensors(
        train_df,
        scaler,
        fit=True,
    )

    x_te, nin_te, nout_te, test_diag_df = prepare_dataset_tensors(
        test_df,
        scaler,
        fit=False,
    )

    if SAVE_FEATURE_SNAPSHOTS:
        save_feature_snapshots(
            df_enhanced=df_enhanced,
            scaler=scaler,
        )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(x_tr, nin_tr, nout_tr),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    test_loader = DataLoader(
        TensorDataset(x_te, nin_te, nout_te),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    std_vec = nout_tr.std(dim=0)
    std_vec[std_vec < 1e-6] = 1.0
    std_tensor = std_vec.to(DEVICE)

    print("\n[Observed target diagnostics]")
    print("Carbon balance error from observed conversion/yields:")
    print(f"  Train mean : {train_diag_df['carbon_balance_error_from_observed_data'].mean():.4f}%")
    print(f"  Train max  : {train_diag_df['carbon_balance_error_from_observed_data'].max():.4f}%")
    print(f"  Test mean  : {test_diag_df['carbon_balance_error_from_observed_data'].mean():.4f}%")
    print(f"  Test max   : {test_diag_df['carbon_balance_error_from_observed_data'].max():.4f}%")

    all_summaries = []
    all_topk = []
    all_predictions = []

    for network_name, network_info in NETWORKS.items():
        summary, topk_df, pred_df = train_and_evaluate_network(
            network_name=network_name,
            network_info=network_info,
            train_loader=train_loader,
            test_loader=test_loader,
            test_df=test_df,
            nout_te=nout_te,
            nin_te=nin_te,
            std_tensor=std_tensor,
        )

        all_summaries.append(summary)
        all_topk.append(topk_df)
        all_predictions.append(pred_df)

    summary_all_df = pd.DataFrame(all_summaries)

    topk_all_df = pd.concat(
        all_topk,
        axis=0,
    ).reset_index(drop=True)

    pred_all_df = pd.concat(
        all_predictions,
        axis=0,
    ).reset_index(drop=True)

    print_combined_summary(
        summary_all_df
    )

    save_combined_outputs(
        summary_all_df=summary_all_df,
        topk_all_df=topk_all_df,
        pred_all_df=pred_all_df,
    )


if __name__ == "__main__":
    main()