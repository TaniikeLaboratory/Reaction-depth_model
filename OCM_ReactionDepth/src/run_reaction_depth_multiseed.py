"""
Multi-Seed Reaction-Depth Robustness Analysis
=============================================

This script addresses reviewer Comment 1.1 by repeating the
reaction-depth analysis over multiple random seeds.

Each seed controls:
    1. Low-yield TRAIN/INT split
    2. Neural-network initialization
    3. DataLoader shuffling

Run from project root:
    python src/run_reaction_depth_multiseed.py

Inputs:
    data/catalyst_data.csv
    data/MP_metal_descriptor_snapshot_FIXED.csv
    data/MP_support_descriptor_snapshot_FIXED.csv

Outputs:
    outputs/ReactionDepth_MultiSeed_SeedwiseMetrics.csv
    outputs/ReactionDepth_MultiSeed_AggregatedSummary.csv
    outputs/ReactionDepth_MultiSeed_Predictions.csv
    outputs/ReactionDepth_MultiSeed_SplitAssignments.csv
    outputs/ReactionDepth_MultiSeed_Metadata.json

Reported robustness metrics:
    - Extrapolation MAE
    - Extrapolation Spearman correlation
    - Extrapolation negative-flow violation rate

Species order:
    [CH4, O2, CO, CO2, C2H6, C2H4, H2, H2O]
"""

# =============================================================================
# Imports
# =============================================================================

import gc
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

METAL_SNAPSHOT_PATH = (
    DATA_DIR / "MP_metal_descriptor_snapshot_FIXED.csv"
)

SUPPORT_SNAPSHOT_PATH = (
    DATA_DIR / "MP_support_descriptor_snapshot_FIXED.csv"
)

SEEDWISE_METRICS_PATH = (
    OUTPUT_DIR / "ReactionDepth_MultiSeed_SeedwiseMetrics.csv"
)

AGGREGATED_SUMMARY_PATH = (
    OUTPUT_DIR / "ReactionDepth_MultiSeed_AggregatedSummary.csv"
)

PREDICTIONS_PATH = (
    OUTPUT_DIR / "ReactionDepth_MultiSeed_Predictions.csv"
)

SPLIT_ASSIGNMENTS_PATH = (
    OUTPUT_DIR / "ReactionDepth_MultiSeed_SplitAssignments.csv"
)

METADATA_PATH = (
    OUTPUT_DIR / "ReactionDepth_MultiSeed_Metadata.json"
)


# =============================================================================
# Configuration
# =============================================================================

# Original seed 42 is retained, followed by nine additional seeds.
SEEDS = list(range(42, 52))

EPOCHS = 200
BATCH_SIZE = 64
HIDDEN_DIM = 256
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0

THRESHOLD_YIELD = 11.5
C2_PRODUCT_LOSS_WEIGHT = 5.0

TOLERANCE = 1e-4
EPS = 1e-8

TARGET_COLUMN = "C2y"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Sample standard deviation is reported.
STANDARD_DEVIATION_DDOF = 1

SAVE_PREDICTIONS = True
SAVE_SPLIT_ASSIGNMENTS = True


# =============================================================================
# Descriptor settings
# =============================================================================

SUPPORT_MAPPING = {
    "ZSM-5": "SiO2",
    "BEA": "SiO2",
    "SiCnf": "SiC",
    "SiC": "SiC",
    "BN": "BN",
    "MgO": "MgO",
    "Al2O3": "Al2O3",
    "SiO2": "SiO2",
    "TiO2": "TiO2",
    "ZrO2": "ZrO2",
    "Nb2O5": "Nb2O5",
    "CeO2": "CeO2",
    "n.a.": None,
}

MANUAL_DENSITY_OVERRIDE = {
    "SiCnf": 2.97,
    "ZSM-5": 1.79,
    "BEA": 1.50,
}


# =============================================================================
# Stoichiometry
# =============================================================================

SPECIES_NAMES = [
    "CH4",
    "O2",
    "CO",
    "CO2",
    "C2H6",
    "C2H4",
    "H2",
    "H2O",
]

IDX_CH4 = 0
IDX_O2 = 1
IDX_CO = 2
IDX_CO2 = 3
IDX_C2H6 = 4
IDX_C2H4 = 5
IDX_H2 = 6
IDX_H2O = 7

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

STOICHIOMETRY_MATRIX_10RXN = np.array(
    [
        [-4.0, -2.0, -1.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0,  0.0],
        [-1.0, -3.0, -2.0, -1.0, -2.0, -1.0, -3.0,  0.0, -7.0, -5.0],
        [ 0.0,  2.0,  0.0,  0.0,  2.0,  0.0,  0.0,  0.0,  0.0,  4.0],
        [ 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  2.0,  0.0,  4.0,  0.0],
        [ 2.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0, -1.0, -2.0, -2.0],
        [ 0.0,  0.0,  0.0,  2.0, -1.0,  1.0, -1.0,  1.0,  0.0,  0.0],
        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],
        [ 2.0,  4.0,  2.0,  2.0,  2.0,  2.0,  2.0,  0.0,  6.0,  6.0],
    ],
    dtype=np.float32,
)

SELECTED_REACTIONS = (0, 1, 2, 3, 4)

OBSERVED_SPECIES_IDX = [
    IDX_CH4,
    IDX_CO,
    IDX_CO2,
    IDX_C2H6,
    IDX_C2H4,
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
    "CH4_conv",
    "COy",
    "CO2y",
    "C2H6y",
    "C2H4y",
    TARGET_COLUMN,
]


# =============================================================================
# Utility functions
# =============================================================================

def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Some GPU operations may not have deterministic implementations.
    # warn_only=True prevents the script from stopping in such cases.
    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


def safe_spearman(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    if len(y_true) < 2:
        return np.nan

    rho, _ = spearmanr(
        y_true,
        y_pred,
    )

    if np.isnan(rho):
        return np.nan

    return float(rho)


def safe_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    if len(y_true) == 0:
        return np.nan

    return float(
        mean_absolute_error(
            y_true,
            y_pred,
        )
    )


# =============================================================================
# Descriptor handling
# =============================================================================

def load_descriptor_snapshots(
    metal_path: Path = METAL_SNAPSHOT_PATH,
    support_path: Path = SUPPORT_SNAPSHOT_PATH,
) -> Tuple[
    Dict[str, List[float]],
    Dict[str, List[float]],
]:
    if not metal_path.exists():
        raise FileNotFoundError(
            f"Metal descriptor snapshot not found: {metal_path}"
        )

    if not support_path.exists():
        raise FileNotFoundError(
            f"Support descriptor snapshot not found: {support_path}"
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
        index: row.values.astype(float).tolist()
        for index, row in metal_snapshot_df.iterrows()
    }

    support_db = {
        index: row.values.astype(float).tolist()
        for index, row in support_snapshot_df.iterrows()
    }

    print("\n[Descriptor snapshots loaded]")
    print(f"Metal snapshot   : {path_to_str(metal_path)}")
    print(f"Support snapshot : {path_to_str(support_path)}")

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


# =============================================================================
# Dataset preparation
# =============================================================================

def load_dataset(
    data_path: Path = DATA_PATH,
) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    missing_columns = [
        column
        for column in REQUIRED_RAW_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Permanent row identifier for reproducible split reporting.
    df = df.reset_index(drop=True)
    df["source_row_id"] = np.arange(len(df))

    return df


def add_descriptor_features(
    df: pd.DataFrame,
    metal_data_db: Dict[str, List[float]],
    support_db: Dict[str, List[float]],
) -> pd.DataFrame:
    support_df = pd.DataFrame(
        [
            get_support_features(
                support,
                support_db,
            )
            for support in df["Support"]
        ],
        columns=[
            "Sup_E",
            "Sup_BG",
            "Sup_D",
        ],
    )

    m1_df = pd.DataFrame(
        [
            get_metal_features(
                metal,
                metal_data_db,
            )
            for metal in df["M1"]
        ],
        columns=[
            "M1_EN",
            "M1_Rad",
            "M1_M",
            "M1_Hf",
        ],
    )

    m2_df = pd.DataFrame(
        [
            get_metal_features(
                metal,
                metal_data_db,
            )
            for metal in df["M2"]
        ],
        columns=[
            "M2_EN",
            "M2_Rad",
            "M2_M",
            "M2_Hf",
        ],
    )

    m3_df = pd.DataFrame(
        [
            get_metal_features(
                metal,
                metal_data_db,
            )
            for metal in df["M3"]
        ],
        columns=[
            "M3_EN",
            "M3_Rad",
            "M3_M",
            "M3_Hf",
        ],
    )

    flags_df = pd.DataFrame(
        {
            "Has_M1": (
                df["M1"] != "n.a."
            ).astype(float),

            "Has_M2": (
                df["M2"] != "n.a."
            ).astype(float),

            "Has_M3": (
                df["M3"] != "n.a."
            ).astype(float),
        }
    )

    enhanced_df = pd.concat(
        [
            df.reset_index(drop=True),
            support_df.reset_index(drop=True),
            m1_df.reset_index(drop=True),
            m2_df.reset_index(drop=True),
            m3_df.reset_index(drop=True),
            flags_df.reset_index(drop=True),
        ],
        axis=1,
    )

    missing_feature_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in enhanced_df.columns
    ]

    if missing_feature_columns:
        raise ValueError(
            "Missing generated feature columns: "
            f"{missing_feature_columns}"
        )

    return enhanced_df


def split_dataset(
    df: pd.DataFrame,
    seed: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    low_yield_df = df[
        df[TARGET_COLUMN] <= THRESHOLD_YIELD
    ].copy()

    high_yield_df = df[
        df[TARGET_COLUMN] > THRESHOLD_YIELD
    ].copy()

    train_df, interpolation_df = train_test_split(
        low_yield_df,
        test_size=0.1,
        random_state=seed,
    )

    train_df = train_df.copy()
    interpolation_df = interpolation_df.copy()
    high_yield_df = high_yield_df.copy()

    train_df["split_type"] = "TRAIN"
    interpolation_df["split_type"] = "INT"
    high_yield_df["split_type"] = "EX"

    train_df = train_df.reset_index(drop=True)
    interpolation_df = interpolation_df.reset_index(drop=True)
    high_yield_df = high_yield_df.reset_index(drop=True)

    test_df = pd.concat(
        [
            high_yield_df,
            interpolation_df,
        ],
        axis=0,
    ).reset_index(drop=True)

    split_assignment_df = pd.concat(
        [
            train_df[
                [
                    "source_row_id",
                    TARGET_COLUMN,
                    "Support",
                    "split_type",
                ]
            ],
            interpolation_df[
                [
                    "source_row_id",
                    TARGET_COLUMN,
                    "Support",
                    "split_type",
                ]
            ],
            high_yield_df[
                [
                    "source_row_id",
                    TARGET_COLUMN,
                    "Support",
                    "split_type",
                ]
            ],
        ],
        axis=0,
    ).sort_values(
        "source_row_id"
    ).reset_index(drop=True)

    split_assignment_df.insert(
        0,
        "seed",
        seed,
    )

    return (
        train_df,
        interpolation_df,
        high_yield_df,
        test_df,
        split_assignment_df,
    )


def build_inlet_outlet_vectors_from_observed_data(
    row: pd.Series,
) -> Tuple[List[float], List[float]]:
    ch4_in = float(row["CH4_flow"])
    o2_in = float(row["O2_flow"])

    ch4_conversion = float(row["CH4_conv"])

    co_yield = float(row["COy"])
    co2_yield = float(row["CO2y"])
    c2h6_yield = float(row["C2H6y"])
    c2h4_yield = float(row["C2H4y"])

    ch4_out = (
        ch4_in
        * (1.0 - ch4_conversion / 100.0)
    )

    co_out = (
        co_yield
        / 100.0
        * ch4_in
    )

    co2_out = (
        co2_yield
        / 100.0
        * ch4_in
    )

    c2h6_out = (
        c2h6_yield
        / 100.0
        * ch4_in
        / 2.0
    )

    c2h4_out = (
        c2h4_yield
        / 100.0
        * ch4_in
        / 2.0
    )

    inlet_vector = [
        ch4_in,
        o2_in,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    outlet_vector = [
        ch4_out,
        0.0,
        co_out,
        co2_out,
        c2h6_out,
        c2h4_out,
        0.0,
        0.0,
    ]

    return inlet_vector, outlet_vector


def prepare_dataset_tensors(
    data_df: pd.DataFrame,
    scaler: StandardScaler,
    fit: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    x_raw = data_df[
        FEATURE_COLUMNS
    ].values.astype(np.float32)

    x_raw = np.nan_to_num(x_raw)

    if fit:
        x_scaled = scaler.fit_transform(x_raw)
    else:
        x_scaled = scaler.transform(x_raw)

    inlet_vectors = []
    outlet_vectors = []

    for _, row in data_df.iterrows():
        inlet_vector, outlet_vector = (
            build_inlet_outlet_vectors_from_observed_data(
                row
            )
        )

        inlet_vectors.append(inlet_vector)
        outlet_vectors.append(outlet_vector)

    return (
        torch.tensor(
            x_scaled,
            dtype=torch.float32,
        ),
        torch.tensor(
            inlet_vectors,
            dtype=torch.float32,
        ),
        torch.tensor(
            outlet_vectors,
            dtype=torch.float32,
        ),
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
        hidden_dim: int,
    ) -> None:
        super().__init__()

        self.register_buffer(
            "S",
            s_tensor,
        )

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.LeakyReLU(0.1),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.LeakyReLU(0.1),
        )

        self.fc_alpha = nn.Linear(
            hidden_dim,
            1,
        )

        self.fc_p = nn.Linear(
            hidden_dim,
            num_reactions,
        )

        nn.init.constant_(
            self.fc_alpha.bias,
            2.0,
        )

    def forward(
        self,
        x: torch.Tensor,
        n_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(x)

        alpha = F.softplus(
            self.fc_alpha(hidden)
        )

        pathway_distribution = F.softmax(
            self.fc_p(hidden),
            dim=1,
        )

        reaction_depth = (
            alpha
            * pathway_distribution
        )

        outlet_flow = (
            n_in
            + torch.matmul(
                reaction_depth,
                self.S.t(),
            )
        )

        return outlet_flow, reaction_depth


def compute_physics_informed_loss(
    predicted_flow: torch.Tensor,
    target_flow: torch.Tensor,
    std_tensor: torch.Tensor,
) -> torch.Tensor:
    normalized_difference = (
        predicted_flow
        - target_flow
    ) / std_tensor

    squared_error = (
        normalized_difference ** 2
    )

    species_weights = torch.zeros_like(
        squared_error
    )

    species_weights[
        :,
        OBSERVED_SPECIES_IDX,
    ] = 1.0

    species_weights[
        :,
        [IDX_C2H6, IDX_C2H4],
    ] *= C2_PRODUCT_LOSS_WEIGHT

    return (
        squared_error
        * species_weights
    ).mean()


# =============================================================================
# Training and evaluation
# =============================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    std_tensor: torch.Tensor,
    seed: int,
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

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0

        for batch_x, batch_inlet, batch_outlet in train_loader:
            batch_x = batch_x.to(DEVICE)
            batch_inlet = batch_inlet.to(DEVICE)
            batch_outlet = batch_outlet.to(DEVICE)

            optimizer.zero_grad()

            predicted_flow, _ = model(
                batch_x,
                batch_inlet,
            )

            loss = compute_physics_informed_loss(
                predicted_flow=predicted_flow,
                target_flow=batch_outlet,
                std_tensor=std_tensor,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            running_loss += (
                loss.item()
                * batch_x.size(0)
            )

        scheduler.step()

        if (
            epoch == 0
            or (epoch + 1) % 25 == 0
            or epoch + 1 == EPOCHS
        ):
            epoch_loss = (
                running_loss
                / len(train_loader.dataset)
            )

            print(
                f"Seed {seed:3d} | "
                f"Epoch {epoch + 1:3d}/{EPOCHS} | "
                f"Loss={epoch_loss:.6f}"
            )

    return model


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    model.eval()

    predicted_c2y_list = []
    predicted_flow_list = []
    predicted_reaction_depth_list = []

    carbon_factor = torch.tensor(
        [1, 1, 1, 1, 2, 2, 1, 1],
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        for batch_x, batch_inlet, _ in test_loader:
            batch_x = batch_x.to(DEVICE)
            batch_inlet = batch_inlet.to(DEVICE)

            predicted_flow, reaction_depth = model(
                batch_x,
                batch_inlet,
            )

            ch4_in = (
                batch_inlet[
                    :,
                    IDX_CH4:IDX_CH4 + 1,
                ]
                + EPS
            )

            predicted_yield_vector = (
                predicted_flow
                * carbon_factor
                / ch4_in
            ) * 100.0

            predicted_c2y = (
                predicted_yield_vector[:, IDX_C2H6]
                + predicted_yield_vector[:, IDX_C2H4]
            )

            predicted_c2y_list.append(
                predicted_c2y.cpu().numpy()
            )

            predicted_flow_list.append(
                predicted_flow.cpu().numpy()
            )

            predicted_reaction_depth_list.append(
                reaction_depth.cpu().numpy()
            )

    return (
        np.concatenate(
            predicted_c2y_list,
            axis=0,
        ),
        np.concatenate(
            predicted_flow_list,
            axis=0,
        ),
        np.concatenate(
            predicted_reaction_depth_list,
            axis=0,
        ),
    )


# =============================================================================
# Metrics
# =============================================================================

def compute_prediction_metrics(
    observed_c2y: np.ndarray,
    predicted_c2y: np.ndarray,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
) -> Dict[str, float]:
    observed_int = observed_c2y[mask_int]
    predicted_int = predicted_c2y[mask_int]

    observed_ex = observed_c2y[mask_ex]
    predicted_ex = predicted_c2y[mask_ex]

    return {
        "MAE_INT": safe_mae(
            observed_int,
            predicted_int,
        ),
        "Spearman_INT": safe_spearman(
            observed_int,
            predicted_int,
        ),
        "MAE_EX": safe_mae(
            observed_ex,
            predicted_ex,
        ),
        "Spearman_EX": safe_spearman(
            observed_ex,
            predicted_ex,
        ),
    }


def compute_violation_metrics(
    predicted_ex_flow: np.ndarray,
) -> Dict[str, object]:
    negative_mask = (
        predicted_ex_flow
        < -TOLERANCE
    )

    sample_violation_mask = (
        negative_mask.any(axis=1)
    )

    observed_species_negative_mask = (
        predicted_ex_flow[
            :,
            OBSERVED_SPECIES_IDX,
        ]
        < -TOLERANCE
    )

    observed_species_sample_violation = (
        observed_species_negative_mask.any(axis=1)
    )

    return {
        "sample_violation_mask": sample_violation_mask,

        "Violation_rate_EX_percent": (
            sample_violation_mask.mean()
            * 100.0
        ),

        "Violated_count_EX": int(
            sample_violation_mask.sum()
        ),

        "Observed_species_violation_rate_EX_percent": (
            observed_species_sample_violation.mean()
            * 100.0
        ),

        "O2_violation_rate_EX_percent": (
            (
                predicted_ex_flow[:, IDX_O2]
                < -TOLERANCE
            ).mean()
            * 100.0
        ),
    }


# =============================================================================
# Single-seed execution
# =============================================================================

def run_single_seed(
    seed: int,
    df_enhanced: pd.DataFrame,
    s_tensor: torch.Tensor,
) -> Tuple[
    Dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
]:
    print("\n" + "=" * 90)
    print(f"Running seed {seed}")
    print("=" * 90)

    set_random_seed(seed)

    (
        train_df,
        interpolation_df,
        extrapolation_df,
        test_df,
        split_assignment_df,
    ) = split_dataset(
        df=df_enhanced,
        seed=seed,
    )

    scaler = StandardScaler()

    x_train, inlet_train, outlet_train = (
        prepare_dataset_tensors(
            data_df=train_df,
            scaler=scaler,
            fit=True,
        )
    )

    x_test, inlet_test, outlet_test = (
        prepare_dataset_tensors(
            data_df=test_df,
            scaler=scaler,
            fit=False,
        )
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    train_loader = DataLoader(
        TensorDataset(
            x_train,
            inlet_train,
            outlet_train,
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    test_loader = DataLoader(
        TensorDataset(
            x_test,
            inlet_test,
            outlet_test,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    outlet_std = outlet_train.std(
        dim=0
    )

    outlet_std[
        outlet_std < 1e-6
    ] = 1.0

    std_tensor = outlet_std.to(DEVICE)

    # Reapply the seed immediately before model initialization.
    set_random_seed(seed)

    model = ReactionExtentNeuralNetwork(
        input_dim=len(FEATURE_COLUMNS),
        num_reactions=len(SELECTED_REACTIONS),
        s_tensor=s_tensor,
        hidden_dim=HIDDEN_DIM,
    ).to(DEVICE)

    model = train_model(
        model=model,
        train_loader=train_loader,
        std_tensor=std_tensor,
        seed=seed,
    )

    (
        predicted_c2y,
        predicted_flow,
        predicted_reaction_depth,
    ) = evaluate_model(
        model=model,
        test_loader=test_loader,
    )

    observed_c2y = test_df[
        TARGET_COLUMN
    ].values.astype(np.float32)

    split_type_array = test_df[
        "split_type"
    ].values

    mask_int = (
        split_type_array == "INT"
    )

    mask_ex = (
        split_type_array == "EX"
    )

    prediction_metrics = (
        compute_prediction_metrics(
            observed_c2y=observed_c2y,
            predicted_c2y=predicted_c2y,
            mask_int=mask_int,
            mask_ex=mask_ex,
        )
    )

    predicted_ex_flow = (
        predicted_flow[mask_ex]
    )

    violation_metrics = (
        compute_violation_metrics(
            predicted_ex_flow=predicted_ex_flow,
        )
    )

    result_row = {
        "Seed": seed,

        "N_TRAIN": len(train_df),
        "N_INT": len(interpolation_df),
        "N_EX": len(extrapolation_df),

        "MAE_INT": prediction_metrics["MAE_INT"],
        "Spearman_INT": prediction_metrics["Spearman_INT"],

        "MAE_EX": prediction_metrics["MAE_EX"],
        "Spearman_EX": prediction_metrics["Spearman_EX"],

        "Violation_rate_EX_percent": (
            violation_metrics[
                "Violation_rate_EX_percent"
            ]
        ),

        "Violated_count_EX": (
            violation_metrics[
                "Violated_count_EX"
            ]
        ),

        "Observed_species_violation_rate_EX_percent": (
            violation_metrics[
                "Observed_species_violation_rate_EX_percent"
            ]
        ),

        "O2_violation_rate_EX_percent": (
            violation_metrics[
                "O2_violation_rate_EX_percent"
            ]
        ),
    }

    prediction_df = test_df[
        [
            "source_row_id",
            "split_type",
            "Support",
            TARGET_COLUMN,
        ]
    ].copy()

    prediction_df.insert(
        0,
        "Seed",
        seed,
    )

    prediction_df[
        "Observed_C2y_percent"
    ] = observed_c2y

    prediction_df[
        "Predicted_C2y_percent"
    ] = predicted_c2y

    prediction_df[
        "Absolute_error_C2y"
    ] = np.abs(
        predicted_c2y
        - observed_c2y
    )

    all_species_violation_mask = (
        predicted_flow < -TOLERANCE
    ).any(axis=1)

    prediction_df[
        "Any_negative_flow_violation"
    ] = all_species_violation_mask

    for species_index, species_name in enumerate(
        SPECIES_NAMES
    ):
        prediction_df[
            f"Predicted_{species_name}_flow"
        ] = predicted_flow[:, species_index]

    for local_index, reaction_index in enumerate(
        SELECTED_REACTIONS
    ):
        prediction_df[
            f"Predicted_xi_Rxn{reaction_index}"
        ] = predicted_reaction_depth[
            :,
            local_index,
        ]

    print(
        f"\nSeed {seed} result | "
        f"EX MAE={result_row['MAE_EX']:.4f} | "
        f"EX rho={result_row['Spearman_EX']:.4f} | "
        f"EX violation={result_row['Violation_rate_EX_percent']:.2f}%"
    )

    del model
    del train_loader
    del test_loader
    del x_train
    del x_test
    del inlet_train
    del inlet_test
    del outlet_train
    del outlet_test

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        result_row,
        prediction_df,
        split_assignment_df,
    )


# =============================================================================
# Aggregation
# =============================================================================

def build_aggregated_summary(
    seedwise_df: pd.DataFrame,
) -> pd.DataFrame:
    metric_definitions = [
        (
            "Extrapolation MAE",
            "MAE_EX",
            "C2-yield percentage points",
        ),
        (
            "Extrapolation Spearman correlation",
            "Spearman_EX",
            "Dimensionless",
        ),
        (
            "Extrapolation violation rate",
            "Violation_rate_EX_percent",
            "Percent",
        ),
    ]

    summary_rows = []

    for (
        display_name,
        column_name,
        unit,
    ) in metric_definitions:
        values = seedwise_df[
            column_name
        ].dropna().astype(float)

        mean_value = values.mean()

        standard_deviation = values.std(
            ddof=STANDARD_DEVIATION_DDOF
        )

        summary_rows.append(
            {
                "Metric": display_name,
                "Column": column_name,
                "N_seeds": len(values),
                "Mean": mean_value,
                "Standard_deviation": standard_deviation,
                "Mean_plus_minus_SD": (
                    f"{mean_value:.4f} ± "
                    f"{standard_deviation:.4f}"
                ),
                "Minimum": values.min(),
                "Maximum": values.max(),
                "Unit": unit,
                "SD_definition": (
                    "Sample standard deviation "
                    f"(ddof={STANDARD_DEVIATION_DDOF})"
                ),
            }
        )

    return pd.DataFrame(summary_rows)


# =============================================================================
# Metadata
# =============================================================================

def save_metadata() -> None:
    metadata = {
        "purpose": (
            "Multi-seed robustness analysis addressing "
            "reviewer Comment 1.1."
        ),

        "seed_protocol": {
            "seeds": SEEDS,
            "number_of_seeds": len(SEEDS),
            "seed_controls": [
                "Low-yield TRAIN/INT split",
                "Neural-network initialization",
                "DataLoader shuffling",
            ],
            "original_seed_included": 42 in SEEDS,
        },

        "model_protocol": {
            "model": (
                "NO-QP fixed-hyperparameter "
                "reaction-depth model"
            ),
            "reaction_set": list(
                SELECTED_REACTIONS
            ),
            "reaction_names": [
                REACTION_NAMES[index]
                for index in SELECTED_REACTIONS
            ],
            "reaction_equations": [
                REACTION_EQUATIONS[index]
                for index in SELECTED_REACTIONS
            ],
            "threshold_yield": THRESHOLD_YIELD,
            "C2_product_loss_weight": (
                C2_PRODUCT_LOSS_WEIGHT
            ),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "hidden_dim": HIDDEN_DIM,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "L1_regularization": False,
            "L2_regularization": False,
            "dropout": False,
        },

        "split_protocol": {
            "training": (
                "90% of data with observed "
                f"C2y <= {THRESHOLD_YIELD}%"
            ),
            "interpolation_test": (
                "10% of data with observed "
                f"C2y <= {THRESHOLD_YIELD}%"
            ),
            "extrapolation_test": (
                "All data with observed "
                f"C2y > {THRESHOLD_YIELD}%"
            ),
        },

        "reported_statistics": {
            "metrics": [
                "MAE_EX",
                "Spearman_EX",
                "Violation_rate_EX_percent",
            ],
            "standard_deviation": (
                "Sample standard deviation"
            ),
            "ddof": STANDARD_DEVIATION_DDOF,
        },

        "descriptor_files": {
            "metal": path_to_str(
                METAL_SNAPSHOT_PATH
            ),
            "support": path_to_str(
                SUPPORT_SNAPSHOT_PATH
            ),
        },

        "outputs": {
            "seedwise_metrics": path_to_str(
                SEEDWISE_METRICS_PATH
            ),
            "aggregated_summary": path_to_str(
                AGGREGATED_SUMMARY_PATH
            ),
            "predictions": (
                path_to_str(PREDICTIONS_PATH)
                if SAVE_PREDICTIONS
                else "Not saved"
            ),
            "split_assignments": (
                path_to_str(SPLIT_ASSIGNMENTS_PATH)
                if SAVE_SPLIT_ASSIGNMENTS
                else "Not saved"
            ),
        },

        "device": str(DEVICE),
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print(
        "Multi-seed reaction-depth robustness analysis"
    )

    print(f"Project root : {ROOT}")
    print(f"Device       : {DEVICE}")
    print(f"Seeds        : {SEEDS}")
    print(f"N seeds      : {len(SEEDS)}")
    print(f"Threshold    : {THRESHOLD_YIELD}")
    print(
        f"C2 loss weight: {C2_PRODUCT_LOSS_WEIGHT}"
    )

    metal_data_db, support_db = (
        load_descriptor_snapshots()
    )

    raw_df = load_dataset(
        DATA_PATH
    )

    df_enhanced = add_descriptor_features(
        df=raw_df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    selected_stoichiometry = (
        STOICHIOMETRY_MATRIX_10RXN[
            :,
            SELECTED_REACTIONS,
        ]
    )

    s_tensor = torch.tensor(
        selected_stoichiometry,
        dtype=torch.float32,
        device=DEVICE,
    )

    seedwise_rows = []
    prediction_frames = []
    split_assignment_frames = []

    for seed in SEEDS:
        (
            result_row,
            prediction_df,
            split_assignment_df,
        ) = run_single_seed(
            seed=seed,
            df_enhanced=df_enhanced,
            s_tensor=s_tensor,
        )

        seedwise_rows.append(
            result_row
        )

        if SAVE_PREDICTIONS:
            prediction_frames.append(
                prediction_df
            )

        if SAVE_SPLIT_ASSIGNMENTS:
            split_assignment_frames.append(
                split_assignment_df
            )

    seedwise_df = pd.DataFrame(
        seedwise_rows
    )

    aggregated_summary_df = (
        build_aggregated_summary(
            seedwise_df
        )
    )

    seedwise_df.to_csv(
        SEEDWISE_METRICS_PATH,
        index=False,
    )

    aggregated_summary_df.to_csv(
        AGGREGATED_SUMMARY_PATH,
        index=False,
    )

    if SAVE_PREDICTIONS:
        all_predictions_df = pd.concat(
            prediction_frames,
            axis=0,
            ignore_index=True,
        )

        all_predictions_df.to_csv(
            PREDICTIONS_PATH,
            index=False,
        )

    if SAVE_SPLIT_ASSIGNMENTS:
        all_split_assignments_df = pd.concat(
            split_assignment_frames,
            axis=0,
            ignore_index=True,
        )

        all_split_assignments_df.to_csv(
            SPLIT_ASSIGNMENTS_PATH,
            index=False,
        )

    save_metadata()

    print("\n" + "=" * 100)
    print("Seed-wise results")
    print("=" * 100)

    print(
        seedwise_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 100)
    print("Aggregated mean ± SD")
    print("=" * 100)

    print(
        aggregated_summary_df[
            [
                "Metric",
                "N_seeds",
                "Mean",
                "Standard_deviation",
                "Mean_plus_minus_SD",
                "Minimum",
                "Maximum",
                "Unit",
            ]
        ].to_string(
            index=False
        )
    )

    print("\nSaved files:")
    print(
        f" - {path_to_str(SEEDWISE_METRICS_PATH)}"
    )
    print(
        f" - {path_to_str(AGGREGATED_SUMMARY_PATH)}"
    )

    if SAVE_PREDICTIONS:
        print(
            f" - {path_to_str(PREDICTIONS_PATH)}"
        )

    if SAVE_SPLIT_ASSIGNMENTS:
        print(
            f" - {path_to_str(SPLIT_ASSIGNMENTS_PATH)}"
        )

    print(
        f" - {path_to_str(METADATA_PATH)}"
    )


if __name__ == "__main__":
    main()