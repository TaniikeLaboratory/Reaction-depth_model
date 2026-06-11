"""
Reaction-Depth Learning Model for OCM Catalyst Extrapolation
============================================================

NO-QP fixed-hyperparameter reaction-depth model.

Run from project root:
    python src/01_run_reaction_depth_model.py

Inputs:
    data/catalyst_data.csv
    data/MP_metal_descriptor_snapshot_FIXED.csv
    data/MP_support_descriptor_snapshot_FIXED.csv

Outputs:
    outputs/ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Summary.csv
    outputs/ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv
    outputs/ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Metadata.json
    outputs/ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_ModelState.pt
    figures/JPCL_Parity_Observed_vs_Predicted_C2y_NO_QP_FixedParams_NoReg_NoDropout.png

Species order:
    [CH4, O2, CO, CO2, C2H6, C2H4, H2, H2O]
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

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from scipy.stats import spearmanr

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

FEATURE_MATRIX_PATH = OUTPUT_DIR / "FeatureMatrix_FIXED_DESCRIPTOR_VERSION.csv"
FEATURE_SCALER_PATH = OUTPUT_DIR / "FeatureScaler_FIXED_DESCRIPTOR_VERSION.json"

SUMMARY_CSV_PATH = OUTPUT_DIR / "ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Summary.csv"
FINAL_PREDICTION_CSV_PATH = OUTPUT_DIR / "ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"
METADATA_JSON_PATH = OUTPUT_DIR / "ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Metadata.json"
MODEL_STATE_PATH = OUTPUT_DIR / "ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_ModelState.pt"

TOPK_CSV_PATH = OUTPUT_DIR / "TopK_Catalyst_Screening_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"
TOPRANKED_CSV_PATH = OUTPUT_DIR / "TopRanked_Candidates_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"

TRAIN_DIAGNOSTIC_CSV_PATH = OUTPUT_DIR / "TargetDiagnostics_Train_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"
TEST_DIAGNOSTIC_CSV_PATH = OUTPUT_DIR / "TargetDiagnostics_Test_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"

PARITY_FIGURE_PATH = FIGURE_DIR / "JPCL_Parity_Observed_vs_Predicted_C2y_NO_QP_FixedParams_NoReg_NoDropout.png"


def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# Configuration
# =============================================================================

MP_API_KEY = os.environ.get("MP_API_KEY", None)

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Output control
# =============================================================================

SAVE_DIAGNOSTIC_OUTPUTS = False
SAVE_TOPK_OUTPUTS = False
SAVE_FEATURE_SNAPSHOTS = False
SAVE_MODEL_STATE = True
SAVE_PARITY_PLOT = True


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

METAL_LIST = [
    "Mn", "Ti", "V", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Mo", "Pd", "W", "La", "Ce", "Nd",
    "Eu", "Tb", "Hf", "Na", "Li", "Mg", "K", "Ca",
    "Sr", "Ba",
]


# =============================================================================
# Stoichiometry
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
    [-4.0, -2.0, -1.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0, -3.0, -2.0, -1.0, -2.0, -1.0, -3.0,  0.0, -7.0, -5.0],
    [ 0.0,  2.0,  0.0,  0.0,  2.0,  0.0,  0.0,  0.0,  0.0,  4.0],
    [ 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  2.0,  0.0,  4.0,  0.0],
    [ 2.0,  0.0,  0.0, -2.0,  0.0,  0.0,  0.0, -1.0, -2.0, -2.0],
    [ 0.0,  0.0,  0.0,  2.0, -1.0,  1.0, -1.0,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],
    [ 2.0,  4.0,  2.0,  2.0,  2.0,  2.0,  2.0,  0.0,  6.0,  6.0],
], dtype=np.float32)

SELECTED_REACTIONS = (0, 1, 2, 3, 4)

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

TARGET_COLUMN = "C2y"


# =============================================================================
# Utility functions
# =============================================================================

def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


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


# =============================================================================
# Descriptor functions
# =============================================================================

def save_descriptor_snapshots(
    metal_data_db: Dict[str, List[float]],
    support_db: Dict[str, List[float]],
    metal_path: Path = METAL_SNAPSHOT_PATH,
    support_path: Path = SUPPORT_SNAPSHOT_PATH,
) -> None:
    metal_snapshot_df = pd.DataFrame.from_dict(
        metal_data_db,
        orient="index",
        columns=[
            "Electronegativity",
            "Ionic_radius",
            "Atomic_mass",
            "Formation_energy",
        ],
    )

    support_snapshot_df = pd.DataFrame.from_dict(
        support_db,
        orient="index",
        columns=[
            "Formation_energy",
            "Band_gap",
            "Density",
        ],
    )

    metal_snapshot_df.index.name = "Element"
    support_snapshot_df.index.name = "Support"

    metal_snapshot_df.to_csv(metal_path)
    support_snapshot_df.to_csv(support_path)

    print("\n[Descriptor snapshot saved]")
    print(f"Metal descriptor snapshot   : {path_to_str(metal_path)}")
    print(f"Support descriptor snapshot : {path_to_str(support_path)}")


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
    print(f"Metal descriptor snapshot   : {path_to_str(metal_path)}")
    print(f"Support descriptor snapshot : {path_to_str(support_path)}")

    return metal_data_db, support_db


def build_descriptor_db_from_materials_project() -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    if MP_API_KEY is None:
        raise ValueError(
            "Descriptor snapshot files were not found, and MP_API_KEY is not set. "
            "Either provide MP_API_KEY or place fixed snapshot CSV files in data/."
        )

    from pymatgen.core import Element
    from mp_api.client import MPRester

    metal_data_db = {}
    support_db = {}

    print("\nDescriptor snapshot files were not found.")
    print("Retrieving material descriptors from Materials Project...")
    print("After this run, fixed descriptor snapshots will be saved and reused.")

    with MPRester(MP_API_KEY) as mpr:

        for metal in METAL_LIST:
            element = Element(metal)

            try:
                docs = mpr.materials.summary.search(
                    chemsys=f"{metal}-O",
                    is_stable=True,
                    fields=["formation_energy_per_atom"],
                )

                form_e = (
                    min([d.formation_energy_per_atom for d in docs])
                    if docs else 0.0
                )

            except Exception:
                form_e = 0.0

            metal_data_db[metal] = [
                element.X if element.X else 0.0,
                float(element.average_ionic_radius) if element.average_ionic_radius else 0.0,
                float(element.atomic_mass),
                form_e,
            ]

        for support_name, formula in SUPPORT_MAPPING.items():

            if formula is None:
                support_db[support_name] = [0.0, 0.0, 0.0]
                continue

            try:
                docs = mpr.materials.summary.search(
                    formula=formula,
                    is_stable=True,
                    fields=[
                        "formation_energy_per_atom",
                        "band_gap",
                        "density",
                    ],
                )

                if docs:
                    best_doc = sorted(
                        docs,
                        key=lambda x: x.formation_energy_per_atom,
                    )[0]

                    val_e = (
                        best_doc.formation_energy_per_atom
                        if best_doc.formation_energy_per_atom is not None
                        else 0.0
                    )

                    val_bg = (
                        best_doc.band_gap
                        if best_doc.band_gap is not None
                        else 0.0
                    )

                    val_d = (
                        best_doc.density
                        if best_doc.density is not None
                        else 0.0
                    )

                else:
                    val_e, val_bg, val_d = 0.0, 0.0, 0.0

            except Exception:
                val_e, val_bg, val_d = 0.0, 0.0, 0.0

            if support_name in MANUAL_DENSITY_OVERRIDE:
                val_d = MANUAL_DENSITY_OVERRIDE[support_name]

            support_db[support_name] = [val_e, val_bg, val_d]

    save_descriptor_snapshots(metal_data_db, support_db)

    return metal_data_db, support_db


def load_or_build_descriptor_db() -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    if METAL_SNAPSHOT_PATH.exists() and SUPPORT_SNAPSHOT_PATH.exists():
        return load_descriptor_snapshots()

    return build_descriptor_db_from_materials_project()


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

def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Expected file: data/catalyst_data.csv"
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df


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


def check_required_columns(df: pd.DataFrame) -> None:
    required_cols = FEATURE_COLUMNS + [
        TARGET_COLUMN,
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
        raise ValueError(f"Missing columns: {missing_cols}")


def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    low_yield_df = df[
        df[TARGET_COLUMN] <= THRESHOLD_YIELD
    ].copy().reset_index(drop=True)

    high_yield_df = df[
        df[TARGET_COLUMN] > THRESHOLD_YIELD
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
    x_raw = data_df[FEATURE_COLUMNS].values.astype(np.float32)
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

    main_loss = (
        mse * weights
    ).mean()

    return main_loss


# =============================================================================
# Training and evaluation
# =============================================================================

def train_model(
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

            batch_size = bx.size(0)
            running_total_loss += total_loss.item() * batch_size

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            n_train = len(train_loader.dataset)
            epoch_total_loss = running_total_loss / n_train

            print(
                f"Epoch {epoch+1:3d}/{EPOCHS} | "
                f"Loss={epoch_total_loss:.4f}"
            )

    return model


def evaluate_model(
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


# =============================================================================
# Metric functions
# =============================================================================

def compute_prediction_metrics(
    observed_c2y: np.ndarray,
    predicted_c2y: np.ndarray,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
) -> Dict[str, float]:
    y_int_t = observed_c2y[mask_int]
    y_int_p = predicted_c2y[mask_int]

    y_ex_t = observed_c2y[mask_ex]
    y_ex_p = predicted_c2y[mask_ex]

    return {
        "mae_int": safe_mae(y_int_t, y_int_p),
        "spearman_int": safe_spearman(y_int_t, y_int_p),
        "mae_ex": safe_mae(y_ex_t, y_ex_p),
        "spearman_ex": safe_spearman(y_ex_t, y_ex_p),
    }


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
        "negative_mask_all": negative_mask_all,
        "is_violated_all": is_violated_all,
        "violation_rate": is_violated_all.mean() * 100.0,
        "violated_count": int(is_violated_all.sum()),
        "species_violation_counts": species_violation_counts,
        "observed_species_violation_rate": is_violated_observed_species.mean() * 100.0,
        "observed_species_violated_count": int(is_violated_observed_species.sum()),
        "o2_violation_rate": (pred_ex_flow[:, IDX_O2] < -TOLERANCE).mean() * 100.0,
        "h2_violation_rate": (pred_ex_flow[:, IDX_H2] < -TOLERANCE).mean() * 100.0,
        "h2o_violation_rate": (pred_ex_flow[:, IDX_H2O] < -TOLERANCE).mean() * 100.0,
        "co2_violation_rate": (pred_ex_flow[:, IDX_CO2] < -TOLERANCE).mean() * 100.0,
    }


def compute_carbon_balance_metrics(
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


def compute_topk_screening(
    test_df: pd.DataFrame,
    mask_ex: np.ndarray,
    y_ex_t: np.ndarray,
    y_ex_p: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ex_screen_df = test_df.loc[mask_ex].copy().reset_index(drop=True)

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
        ex_screen_df["Observed C2y (%)"]
        >= HIT_THRESHOLD
    ).mean()

    topk_rows = []

    for k in TOP_K_LIST:
        k_eff = min(k, len(ex_screen_df))

        topk_df = ex_screen_df.head(k_eff)

        hit_rate = (
            topk_df["Observed C2y (%)"]
            >= HIT_THRESHOLD
        ).mean()

        enrichment_factor = (
            hit_rate / baseline_success_rate
            if baseline_success_rate > 0
            else np.nan
        )

        topk_rows.append({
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
    test_df: pd.DataFrame,
    observed_c2y: np.ndarray,
    predicted_c2y: np.ndarray,
    pred_flow_all: np.ndarray,
    xi_pred_all: np.ndarray,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
) -> pd.DataFrame:
    final_prediction_df = test_df.copy()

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

    for local_idx, rxn_idx in enumerate(SELECTED_REACTIONS):
        final_prediction_df[f"Predicted xi Rxn{rxn_idx}"] = xi_pred_all[:, local_idx]

    return final_prediction_df


# =============================================================================
# Saving and plotting
# =============================================================================

def save_scaler_parameters(
    scaler: StandardScaler,
) -> None:
    scaler_params = {
        "feature_cols": FEATURE_COLUMNS,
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


def save_result_files(
    model: nn.Module,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_diag_df: pd.DataFrame,
    test_diag_df: pd.DataFrame,
    final_prediction_df: pd.DataFrame,
    topk_result_df: pd.DataFrame,
    ex_screen_df: pd.DataFrame,
    metrics: Dict[str, float],
    violation_metrics: Dict[str, object],
    carbon_metrics: Dict[str, float],
) -> None:
    species_violation_counts = violation_metrics["species_violation_counts"]

    summary_df = pd.DataFrame([{
        "Model": "Reaction-depth model",
        "Protocol": "NO-QP fixed hyperparameters without L1/L2/dropout",
        "Reaction Set": str(SELECTED_REACTIONS),
        "Split basis": "Observed C2y(%)",
        "Training target": "Outlet flow derived from observed conversion/yields",
        "Evaluation target": "Observed C2y(%)",
        "Prediction output": "Predicted C2y(%)",
        "Target C-balance correction": "Not used",
        "L1 regularization": "Not used",
        "L2 regularization": "Not used",
        "Dropout": "Not used",

        "MAE (INT, observed C2y)": metrics["mae_int"],
        "rho (INT, observed C2y)": metrics["spearman_int"],
        "MAE (EX, observed C2y)": metrics["mae_ex"],
        "rho (EX, observed C2y)": metrics["spearman_ex"],

        "All-species violation rate (EX, %)": violation_metrics["violation_rate"],
        "All-species violated count (EX)": violation_metrics["violated_count"],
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
    }])

    summary_df.to_csv(
        SUMMARY_CSV_PATH,
        index=False,
    )

    final_prediction_df.to_csv(
        FINAL_PREDICTION_CSV_PATH,
        index=False,
    )

    if SAVE_TOPK_OUTPUTS:
        topk_result_df.to_csv(
            TOPK_CSV_PATH,
            index=False,
        )

        ex_screen_df.to_csv(
            TOPRANKED_CSV_PATH,
            index=False,
        )

    if SAVE_DIAGNOSTIC_OUTPUTS:
        train_diag_with_split_df = train_df[["split_type", TARGET_COLUMN]].reset_index(drop=True).copy()
        train_diag_with_split_df = pd.concat(
            [
                train_diag_with_split_df,
                train_diag_df.reset_index(drop=True),
            ],
            axis=1,
        )

        test_diag_with_split_df = test_df[["split_type", TARGET_COLUMN]].reset_index(drop=True).copy()
        test_diag_with_split_df = pd.concat(
            [
                test_diag_with_split_df,
                test_diag_df.reset_index(drop=True),
            ],
            axis=1,
        )

        train_diag_with_split_df.to_csv(
            TRAIN_DIAGNOSTIC_CSV_PATH,
            index=False,
        )

        test_diag_with_split_df.to_csv(
            TEST_DIAGNOSTIC_CSV_PATH,
            index=False,
        )

    metadata = {
        "protocol": {
            "model": "NO-QP fixed-hyperparameter reaction-depth model",
            "reaction_set": SELECTED_REACTIONS,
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
        },
        "descriptor_snapshot": {
            "metal_descriptor_file": path_to_str(METAL_SNAPSHOT_PATH),
            "support_descriptor_file": path_to_str(SUPPORT_SNAPSHOT_PATH),
            "feature_matrix_file": path_to_str(FEATURE_MATRIX_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
            "feature_scaler_file": path_to_str(FEATURE_SCALER_PATH) if SAVE_FEATURE_SNAPSHOTS else "Not saved",
            "materials_project_api_called_only_if_snapshot_missing": True,
        },
        "reaction_set": {
            "indices": SELECTED_REACTIONS,
            "names": [REACTION_NAMES[i] for i in SELECTED_REACTIONS],
            "equations": [REACTION_EQUATIONS[i] for i in SELECTED_REACTIONS],
        },
        "species_order": SPECIES_NAMES,
        "observed_species_used_for_loss": OBSERVED_SPECIES_NAMES,
        "unobserved_species_not_directly_fitted": [
            "O2",
            "H2",
            "H2O",
        ],
        "fixed_hyperparameters": {
            "HIDDEN_DIM": HIDDEN_DIM,
            "LEARNING_RATE": LEARNING_RATE,
            "WEIGHT_DECAY": WEIGHT_DECAY,
            "EPOCHS": EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
        },
        "saved_outputs": {
            "summary_csv": path_to_str(SUMMARY_CSV_PATH),
            "final_predictions_csv": path_to_str(FINAL_PREDICTION_CSV_PATH),
            "metadata_json": path_to_str(METADATA_JSON_PATH),
            "model_state": path_to_str(MODEL_STATE_PATH) if SAVE_MODEL_STATE else "Not saved",
            "topk_outputs_saved": SAVE_TOPK_OUTPUTS,
            "diagnostic_outputs_saved": SAVE_DIAGNOSTIC_OUTPUTS,
            "feature_snapshots_saved": SAVE_FEATURE_SNAPSHOTS,
            "parity_plot_saved": SAVE_PARITY_PLOT,
        },
    }

    with open(
        METADATA_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            ensure_ascii=False,
        )

    if SAVE_MODEL_STATE:
        torch.save(
            model.state_dict(),
            MODEL_STATE_PATH,
        )

    print("\nSaved essential files:")
    print(f" - {path_to_str(SUMMARY_CSV_PATH)}")
    print(f" - {path_to_str(FINAL_PREDICTION_CSV_PATH)}")
    print(f" - {path_to_str(METADATA_JSON_PATH)}")

    if SAVE_MODEL_STATE:
        print(f" - {path_to_str(MODEL_STATE_PATH)}")

    if SAVE_TOPK_OUTPUTS:
        print(f" - {path_to_str(TOPK_CSV_PATH)}")
        print(f" - {path_to_str(TOPRANKED_CSV_PATH)}")

    if SAVE_DIAGNOSTIC_OUTPUTS:
        print(f" - {path_to_str(TRAIN_DIAGNOSTIC_CSV_PATH)}")
        print(f" - {path_to_str(TEST_DIAGNOSTIC_CSV_PATH)}")

    if SAVE_FEATURE_SNAPSHOTS:
        print(f" - {path_to_str(FEATURE_MATRIX_PATH)}")
        print(f" - {path_to_str(FEATURE_SCALER_PATH)}")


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


def plot_parity(
    observed_c2y: np.ndarray,
    predicted_c2y: np.ndarray,
    mask_int: np.ndarray,
    mask_ex: np.ndarray,
    metrics: Dict[str, float],
) -> None:
    configure_matplotlib_for_jpcl(font_size=12)

    fig, ax = plt.subplots(
        figsize=(5.5, 5.5),
        dpi=300,
    )

    ax.tick_params(
        top=True,
        right=True,
    )

    max_val = max(
        np.max(observed_c2y),
        np.max(predicted_c2y),
    ) + 5.0

    x_line = np.linspace(
        0,
        max_val,
        200,
    )

    ax.plot(
        x_line,
        x_line,
        color="black",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        label="Ideal fit",
    )

    ax.scatter(
        observed_c2y[mask_int],
        predicted_c2y[mask_int],
        color="#1F4E79",
        alpha=0.4,
        s=35,
        edgecolor="none",
        label=(
            f"Interpolation\n"
            f"(MAE {metrics['mae_int']:.2f}, "
            f"$\\rho$ {metrics['spearman_int']:.2f})"
        ),
    )

    ax.scatter(
        observed_c2y[mask_ex],
        predicted_c2y[mask_ex],
        color="#B22222",
        alpha=0.9,
        s=70,
        marker="D",
        edgecolor="white",
        linewidth=1.0,
        label=(
            f"Extrapolation\n"
            f"(MAE {metrics['mae_ex']:.2f}, "
            f"$\\rho$ {metrics['spearman_ex']:.2f})"
        ),
    )

    ax.axvline(
        x=THRESHOLD_YIELD,
        color="black",
        linestyle=":",
        linewidth=1.3,
    )

    ax.set_xlabel(
        r"Observed $\mathbf{\mathrm{C_2}}$ Yield (%)",
        fontsize=13,
    )

    ax.set_ylabel(
        r"Predicted $\mathbf{\mathrm{C_2}}$ Yield (%)",
        fontsize=13,
    )

    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)

    ax.tick_params(labelsize=11)

    ax.legend(
        loc="upper left",
        fontsize=10.5,
        frameon=False,
    )

    plt.tight_layout()

    plt.savefig(
        PARITY_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSaved: {path_to_str(PARITY_FIGURE_PATH)}")


# =============================================================================
# Reporting
# =============================================================================

def print_initial_protocol() -> None:
    print(f"Project root: {ROOT}")
    print(f"Data path   : {path_to_str(DATA_PATH)}")
    print(f"Output dir  : {path_to_str(OUTPUT_DIR)}")
    print(f"Figure dir  : {path_to_str(FIGURE_DIR)}")
    print(f"Device      : {DEVICE}")

    print("\n[Fixed hyperparameters]")
    print(f"HIDDEN_DIM    : {HIDDEN_DIM}")
    print(f"LEARNING_RATE : {LEARNING_RATE}")
    print(f"WEIGHT_DECAY  : {WEIGHT_DECAY}")
    print(f"EPOCHS        : {EPOCHS}")
    print(f"BATCH_SIZE    : {BATCH_SIZE}")

    print("\n[Output control]")
    print(f"SAVE_TOPK_OUTPUTS       : {SAVE_TOPK_OUTPUTS}")
    print(f"SAVE_DIAGNOSTIC_OUTPUTS : {SAVE_DIAGNOSTIC_OUTPUTS}")
    print(f"SAVE_FEATURE_SNAPSHOTS  : {SAVE_FEATURE_SNAPSHOTS}")
    print(f"SAVE_MODEL_STATE        : {SAVE_MODEL_STATE}")
    print(f"SAVE_PARITY_PLOT        : {SAVE_PARITY_PLOT}")

    print("\n[Evaluation protocol]")
    print("Split basis       : Observed C2y(%)")
    print("Training target   : outlet flow derived from observed conversion/yields")
    print("Evaluation target : Observed C2y(%)")
    print("Prediction output : Predicted C2y(%)")
    print("Target C-balance correction : not used")
    print("Descriptor source : fixed snapshot if available")


def print_selected_reactions() -> None:
    print("\n[Selected representative OCM reactions]")
    print(SELECTED_REACTIONS)

    for idx in SELECTED_REACTIONS:
        print(f"  - {REACTION_NAMES[idx]} | {REACTION_EQUATIONS[idx]}")


def print_split_summary(
    train_df: pd.DataFrame,
    int_df: pd.DataFrame,
    high_yield_df: pd.DataFrame,
    test_df: pd.DataFrame,
    low_yield_total: int,
) -> None:
    print("\n[Data Split: based on observed C2y]")
    print(f"Low-yield total      : {low_yield_total}")
    print(f"Train                : {len(train_df)}")
    print(f"Interpolation test   : {len(int_df)}")
    print(f"Extrapolation test   : {len(high_yield_df)}")
    print(f"Final test total     : {len(test_df)}")

    print("\n[Observed C2y ranges]")
    print(f"Train observed C2y range : {train_df[TARGET_COLUMN].min():.3f} - {train_df[TARGET_COLUMN].max():.3f}")
    print(f"INT observed C2y range   : {int_df[TARGET_COLUMN].min():.3f} - {int_df[TARGET_COLUMN].max():.3f}")
    print(f"EX observed C2y range    : {high_yield_df[TARGET_COLUMN].min():.3f} - {high_yield_df[TARGET_COLUMN].max():.3f}")


def print_results(
    metrics: Dict[str, float],
    violation_metrics: Dict[str, object],
    carbon_metrics: Dict[str, float],
    topk_result_df: pd.DataFrame,
) -> None:
    print_header("[RESULT: NO-QP Fixed Hyperparameters | No L1 / No L2 / No Dropout]")

    print(f"Reaction Set          : {SELECTED_REACTIONS}")
    print("Split basis           : Observed C2y(%)")
    print("Training target       : outlet flow derived from observed conversion/yields")
    print("Evaluation target     : Observed C2y(%)")
    print("Prediction output     : Predicted C2y(%)")
    print("Target C-balance correction : not used")
    print("L1/L2/Dropout         : not used")
    print(
        f"Descriptor snapshot   : "
        f"{path_to_str(METAL_SNAPSHOT_PATH)}, {path_to_str(SUPPORT_SNAPSHOT_PATH)}"
    )

    print("\n[Prediction metrics vs observed C2y]")
    print(f"Spearman (INT)        : {metrics['spearman_int']:.4f}")
    print(f"MAE (INT)             : {metrics['mae_int']:.4f}")
    print(f"Spearman (EX)         : {metrics['spearman_ex']:.4f}")
    print(f"MAE (EX)              : {metrics['mae_ex']:.4f}")

    print("\n[Violation metrics: EX]")
    print(f"All-species violation rate      : {violation_metrics['violation_rate']:.2f}%")
    print(f"All-species violated count      : {violation_metrics['violated_count']}")
    print(f"Observed-species violation rate : {violation_metrics['observed_species_violation_rate']:.2f}%")
    print(f"Observed-species violated count : {violation_metrics['observed_species_violated_count']}")
    print(f"O2-only violation rate          : {violation_metrics['o2_violation_rate']:.2f}%")
    print(f"H2-only violation rate          : {violation_metrics['h2_violation_rate']:.2f}%")
    print(f"H2O-only violation rate         : {violation_metrics['h2o_violation_rate']:.2f}%")
    print(f"CO2-only violation rate         : {violation_metrics['co2_violation_rate']:.2f}%")

    print("\nSpecies violation counts:")
    for species, count in zip(SPECIES_NAMES, violation_metrics["species_violation_counts"]):
        print(f"{species:5s}: {int(count)}")

    print("\n[Carbon balance error: EX]")
    print(f"Mean C-balance err (pred, EX)            : {carbon_metrics['mean_carbon_balance_error_pred']:.8f}%")
    print(f"Max  C-balance err (pred, EX)            : {carbon_metrics['max_carbon_balance_error_pred']:.8f}%")
    print(f"Mean C-balance err (observed target, EX) : {carbon_metrics['mean_carbon_balance_error_observed_target']:.8f}%")
    print(f"Max  C-balance err (observed target, EX) : {carbon_metrics['max_carbon_balance_error_observed_target']:.8f}%")

    print("\n[Top-K Catalyst Screening: observed C2y]")
    print(topk_result_df.to_string(index=False))


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print_initial_protocol()

    set_random_seed(SEED)

    metal_data_db, support_db = load_or_build_descriptor_db()

    print("\n[Descriptor DB check]")
    print(f"Number of metal descriptors   : {len(metal_data_db)}")
    print(f"Number of support descriptors : {len(support_db)}")

    s_sub = STOICHIOMETRY_MATRIX_10RXN[:, SELECTED_REACTIONS]

    s_tensor = torch.tensor(
        s_sub,
        dtype=torch.float32,
    ).to(DEVICE)

    print_selected_reactions()

    df = load_dataset(DATA_PATH)

    df_enhanced = add_descriptor_features(
        df=df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    check_required_columns(df_enhanced)

    if SAVE_FEATURE_SNAPSHOTS:
        df_enhanced[FEATURE_COLUMNS].to_csv(
            FEATURE_MATRIX_PATH,
            index=False,
        )

    train_df, int_df, high_yield_df, test_df = split_dataset(df_enhanced)

    low_yield_total = len(
        df_enhanced[
            df_enhanced[TARGET_COLUMN] <= THRESHOLD_YIELD
        ]
    )

    print_split_summary(
        train_df=train_df,
        int_df=int_df,
        high_yield_df=high_yield_df,
        test_df=test_df,
        low_yield_total=low_yield_total,
    )

    scaler = StandardScaler()

    X_tr, nin_tr, nout_tr, train_diag_df = prepare_dataset_tensors(
        train_df,
        scaler,
        fit=True,
    )

    X_te, nin_te, nout_te, test_diag_df = prepare_dataset_tensors(
        test_df,
        scaler,
        fit=False,
    )

    if SAVE_FEATURE_SNAPSHOTS:
        save_scaler_parameters(scaler)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(X_tr, nin_tr, nout_tr),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    test_loader = DataLoader(
        TensorDataset(X_te, nin_te, nout_te),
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
    )

    predicted_c2y, pred_flow_all, xi_pred_all = evaluate_model(
        model=model,
        test_loader=test_loader,
    )

    observed_c2y = test_df[TARGET_COLUMN].values.astype(np.float32)

    split_type_array = test_df["split_type"].values

    mask_ex = split_type_array == "EX"
    mask_int = split_type_array == "INT"

    print("\n[Evaluation mask check]")
    print(f"INT count by split_type : {mask_int.sum()}")
    print(f"EX count by split_type  : {mask_ex.sum()}")
    print(f"Total test count        : {len(test_df)}")

    metrics = compute_prediction_metrics(
        observed_c2y=observed_c2y,
        predicted_c2y=predicted_c2y,
        mask_int=mask_int,
        mask_ex=mask_ex,
    )

    y_ex_t = observed_c2y[mask_ex]
    y_ex_p = predicted_c2y[mask_ex]

    pred_ex_flow = pred_flow_all[mask_ex]

    violation_metrics = compute_violation_metrics(
        pred_ex_flow=pred_ex_flow,
    )

    true_ex_flow = nout_te.cpu().numpy()[mask_ex]
    nin_ex_flow = nin_te.cpu().numpy()[mask_ex]

    carbon_metrics = compute_carbon_balance_metrics(
        pred_ex_flow=pred_ex_flow,
        true_ex_flow=true_ex_flow,
        nin_ex_flow=nin_ex_flow,
    )

    topk_result_df, ex_screen_df = compute_topk_screening(
        test_df=test_df,
        mask_ex=mask_ex,
        y_ex_t=y_ex_t,
        y_ex_p=y_ex_p,
    )

    final_prediction_df = build_final_prediction_dataframe(
        test_df=test_df,
        observed_c2y=observed_c2y,
        predicted_c2y=predicted_c2y,
        pred_flow_all=pred_flow_all,
        xi_pred_all=xi_pred_all,
        mask_int=mask_int,
        mask_ex=mask_ex,
    )

    print_results(
        metrics=metrics,
        violation_metrics=violation_metrics,
        carbon_metrics=carbon_metrics,
        topk_result_df=topk_result_df,
    )

    save_result_files(
        model=model,
        train_df=train_df,
        test_df=test_df,
        train_diag_df=train_diag_df,
        test_diag_df=test_diag_df,
        final_prediction_df=final_prediction_df,
        topk_result_df=topk_result_df,
        ex_screen_df=ex_screen_df,
        metrics=metrics,
        violation_metrics=violation_metrics,
        carbon_metrics=carbon_metrics,
    )

    if SAVE_PARITY_PLOT:
        plot_parity(
            observed_c2y=observed_c2y,
            predicted_c2y=predicted_c2y,
            mask_int=mask_int,
            mask_ex=mask_ex,
            metrics=metrics,
        )


if __name__ == "__main__":
    main()