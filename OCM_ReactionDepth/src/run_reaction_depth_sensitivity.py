"""
Sensitivity Analysis for the Reaction-Depth Model
=================================================

This script addresses reviewer Comment 1.2 by examining sensitivity to:

1. C2-yield threshold:
       10.5%, 11.5%, and 12.5%
   while fixing the C2-product loss weight at 5.

2. C2-product loss weight:
       1, 5, and 10
   while fixing the C2-yield threshold at 11.5%.

Each condition is repeated using three random seeds:
       42, 43, and 44

The seeds control:
    - Low-yield TRAIN/INT split
    - Neural-network initialization
    - Mini-batch shuffling

Run from project root:
    python src/run_reaction_depth_sensitivity.py

Required model script:
    src/01_run_reaction_depth_model.py

Outputs:
    outputs/ReactionDepth_Sensitivity_Seedwise.csv
    outputs/ReactionDepth_Sensitivity_Aggregated.csv
    outputs/ReactionDepth_Sensitivity_Compact.csv
    outputs/ReactionDepth_Sensitivity_Metadata.json
"""

# =============================================================================
# Imports
# =============================================================================

import gc
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Load the original model script
# =============================================================================

SRC_DIR = Path(__file__).resolve().parent

BASE_MODEL_PATH = (
    SRC_DIR
    / "01_run_reaction_depth_model.py"
)

if not BASE_MODEL_PATH.exists():
    raise FileNotFoundError(
        "The original reaction-depth model script was not found.\n"
        f"Expected location: {BASE_MODEL_PATH}"
    )

MODULE_NAME = "reaction_depth_base"

module_spec = importlib.util.spec_from_file_location(
    MODULE_NAME,
    BASE_MODEL_PATH,
)

if module_spec is None or module_spec.loader is None:
    raise ImportError(
        "Could not create an import specification for:\n"
        f"{BASE_MODEL_PATH}"
    )

base = importlib.util.module_from_spec(
    module_spec
)

sys.modules[MODULE_NAME] = base

module_spec.loader.exec_module(
    base
)


# =============================================================================
# Paths
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDWISE_OUTPUT_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_Sensitivity_Seedwise.csv"
)

AGGREGATED_OUTPUT_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_Sensitivity_Aggregated.csv"
)

COMPACT_OUTPUT_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_Sensitivity_Compact.csv"
)

METADATA_OUTPUT_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_Sensitivity_Metadata.json"
)


# =============================================================================
# Sensitivity-analysis configuration
# =============================================================================

SEEDS = [
    42,
    43,
    44,
]

REFERENCE_THRESHOLD = 11.5
REFERENCE_C2_WEIGHT = 5.0

THRESHOLD_VALUES = [
    10.5,
    11.5,
    12.5,
]

C2_WEIGHT_VALUES = [
    1.0,
    5.0,
    10.0,
]

SD_DDOF = 1


# =============================================================================
# Utility functions
# =============================================================================

def path_to_str(
    path: Path,
) -> str:
    try:
        return str(
            path.relative_to(ROOT)
        )
    except ValueError:
        return str(path)


def is_same_float(
    value_a: float,
    value_b: float,
) -> bool:
    return bool(
        np.isclose(
            value_a,
            value_b,
            rtol=0.0,
            atol=1e-12,
        )
    )


# =============================================================================
# Dataset splitting
# =============================================================================

def split_dataset_with_parameters(
    df: pd.DataFrame,
    threshold: float,
    seed: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Split the dataset using a specified observed C2-yield threshold.

    TRAIN:
        90% of samples with observed C2y <= threshold

    INT:
        10% of samples with observed C2y <= threshold

    EX:
        All samples with observed C2y > threshold
    """
    low_yield_df = df[
        df[base.TARGET_COLUMN] <= threshold
    ].copy()

    high_yield_df = df[
        df[base.TARGET_COLUMN] > threshold
    ].copy()

    if len(low_yield_df) < 2:
        raise ValueError(
            f"Too few low-yield samples at threshold {threshold}."
        )

    if len(high_yield_df) == 0:
        raise ValueError(
            f"No extrapolation samples at threshold {threshold}."
        )

    train_df, int_df = train_test_split(
        low_yield_df,
        test_size=0.1,
        random_state=seed,
        shuffle=True,
    )

    train_df = (
        train_df
        .copy()
        .reset_index(drop=True)
    )

    int_df = (
        int_df
        .copy()
        .reset_index(drop=True)
    )

    high_yield_df = (
        high_yield_df
        .copy()
        .reset_index(drop=True)
    )

    train_df["split_type"] = "TRAIN"
    int_df["split_type"] = "INT"
    high_yield_df["split_type"] = "EX"

    test_df = pd.concat(
        [
            high_yield_df,
            int_df,
        ],
        axis=0,
        ignore_index=True,
    )

    return (
        train_df,
        int_df,
        high_yield_df,
        test_df,
    )


# =============================================================================
# Parameterized loss function
# =============================================================================

def compute_parameterized_loss(
    predicted_flow: torch.Tensor,
    target_flow: torch.Tensor,
    std_tensor: torch.Tensor,
    c2_product_loss_weight: float,
) -> torch.Tensor:
    """
    Use the original flow-reconstruction loss while allowing the
    C2-product loss weight to vary.
    """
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
        base.OBSERVED_SPECIES_IDX,
    ] = 1.0

    species_weights[
        :,
        [
            base.IDX_C2H6,
            base.IDX_C2H4,
        ],
    ] *= c2_product_loss_weight

    total_loss = (
        squared_error
        * species_weights
    ).mean()

    return total_loss


# =============================================================================
# Parameterized training
# =============================================================================

def train_parameterized_model(
    model: nn.Module,
    train_loader: DataLoader,
    std_tensor: torch.Tensor,
    c2_product_loss_weight: float,
    seed: int,
    condition_label: str,
) -> nn.Module:
    optimizer = optim.AdamW(
        model.parameters(),
        lr=base.LEARNING_RATE,
        weight_decay=base.WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=base.EPOCHS,
    )

    for epoch in range(base.EPOCHS):
        model.train()

        running_loss = 0.0

        for (
            batch_x,
            batch_inlet,
            batch_outlet,
        ) in train_loader:
            batch_x = batch_x.to(
                base.DEVICE
            )

            batch_inlet = batch_inlet.to(
                base.DEVICE
            )

            batch_outlet = batch_outlet.to(
                base.DEVICE
            )

            optimizer.zero_grad()

            predicted_flow, _ = model(
                batch_x,
                batch_inlet,
            )

            loss = compute_parameterized_loss(
                predicted_flow=predicted_flow,
                target_flow=batch_outlet,
                std_tensor=std_tensor,
                c2_product_loss_weight=(
                    c2_product_loss_weight
                ),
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

        should_print = (
            epoch == 0
            or (epoch + 1) % 50 == 0
            or epoch + 1 == base.EPOCHS
        )

        if should_print:
            epoch_loss = (
                running_loss
                / len(train_loader.dataset)
            )

            print(
                f"{condition_label} | "
                f"Seed {seed} | "
                f"Epoch {epoch + 1:3d}/{base.EPOCHS} | "
                f"Loss={epoch_loss:.6f}"
            )

    return model


# =============================================================================
# Run one condition and one random seed
# =============================================================================

def run_single_condition(
    df_enhanced: pd.DataFrame,
    s_tensor: torch.Tensor,
    threshold: float,
    c2_product_loss_weight: float,
    seed: int,
    analysis_type: str,
) -> Dict[str, object]:
    condition_label = (
        f"Threshold={threshold:.1f}, "
        f"C2 weight={c2_product_loss_weight:g}"
    )

    print("\n" + "=" * 90)

    print(
        f"{analysis_type} | "
        f"{condition_label} | "
        f"Seed={seed}"
    )

    print("=" * 90)

    base.set_random_seed(seed)

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )

    (
        train_df,
        int_df,
        ex_df,
        test_df,
    ) = split_dataset_with_parameters(
        df=df_enhanced,
        threshold=threshold,
        seed=seed,
    )

    scaler = StandardScaler()

    (
        x_train,
        inlet_train,
        outlet_train,
        _,
    ) = base.prepare_dataset_tensors(
        data_df=train_df,
        scaler=scaler,
        fit=True,
    )

    (
        x_test,
        inlet_test,
        outlet_test,
        _,
    ) = base.prepare_dataset_tensors(
        data_df=test_df,
        scaler=scaler,
        fit=False,
    )

    loader_generator = torch.Generator()

    loader_generator.manual_seed(
        seed
    )

    train_loader = DataLoader(
        TensorDataset(
            x_train,
            inlet_train,
            outlet_train,
        ),
        batch_size=base.BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    test_loader = DataLoader(
        TensorDataset(
            x_test,
            inlet_test,
            outlet_test,
        ),
        batch_size=base.BATCH_SIZE,
        shuffle=False,
    )

    outlet_std = outlet_train.std(
        dim=0
    )

    outlet_std[
        outlet_std < 1e-6
    ] = 1.0

    std_tensor = outlet_std.to(
        base.DEVICE
    )

    # Reset the seed immediately before model initialization.
    base.set_random_seed(seed)

    model = base.ReactionExtentNeuralNetwork(
        input_dim=len(
            base.FEATURE_COLUMNS
        ),
        num_reactions=len(
            base.SELECTED_REACTIONS
        ),
        s_tensor=s_tensor,
        hidden_dim=base.HIDDEN_DIM,
    ).to(
        base.DEVICE
    )

    model = train_parameterized_model(
        model=model,
        train_loader=train_loader,
        std_tensor=std_tensor,
        c2_product_loss_weight=(
            c2_product_loss_weight
        ),
        seed=seed,
        condition_label=condition_label,
    )

    (
        predicted_c2y,
        predicted_flow,
        _,
    ) = base.evaluate_model(
        model=model,
        test_loader=test_loader,
    )

    observed_c2y = test_df[
        base.TARGET_COLUMN
    ].values.astype(
        np.float32
    )

    split_types = test_df[
        "split_type"
    ].values

    mask_int = (
        split_types == "INT"
    )

    mask_ex = (
        split_types == "EX"
    )

    prediction_metrics = (
        base.compute_prediction_metrics(
            observed_c2y=observed_c2y,
            predicted_c2y=predicted_c2y,
            mask_int=mask_int,
            mask_ex=mask_ex,
        )
    )

    predicted_ex_flow = (
        predicted_flow[
            mask_ex
        ]
    )

    violation_metrics = (
        base.compute_violation_metrics(
            pred_ex_flow=predicted_ex_flow,
        )
    )

    result = {
        "Analysis": analysis_type,
        "Seed": seed,

        "C2_yield_threshold_percent": threshold,
        "C2_product_loss_weight": (
            c2_product_loss_weight
        ),

        "N_TRAIN": len(train_df),
        "N_INT": len(int_df),
        "N_EX": len(ex_df),

        "Train_C2y_min": float(
            train_df[
                base.TARGET_COLUMN
            ].min()
        ),

        "Train_C2y_max": float(
            train_df[
                base.TARGET_COLUMN
            ].max()
        ),

        "EX_C2y_min": float(
            ex_df[
                base.TARGET_COLUMN
            ].min()
        ),

        "EX_C2y_max": float(
            ex_df[
                base.TARGET_COLUMN
            ].max()
        ),

        "MAE_INT": (
            prediction_metrics[
                "mae_int"
            ]
        ),

        "Spearman_INT": (
            prediction_metrics[
                "spearman_int"
            ]
        ),

        "MAE_EX": (
            prediction_metrics[
                "mae_ex"
            ]
        ),

        "Spearman_EX": (
            prediction_metrics[
                "spearman_ex"
            ]
        ),

        "Violation_rate_EX_percent": (
            violation_metrics[
                "violation_rate"
            ]
        ),

        "Violated_count_EX": (
            violation_metrics[
                "violated_count"
            ]
        ),

        "O2_violation_rate_EX_percent": (
            violation_metrics[
                "o2_violation_rate"
            ]
        ),

        "Observed_species_violation_rate_EX_percent": (
            violation_metrics[
                "observed_species_violation_rate"
            ]
        ),
    }

    print(
        "\nResult | "
        f"EX MAE={result['MAE_EX']:.4f} | "
        f"EX rho={result['Spearman_EX']:.4f} | "
        f"Violation="
        f"{result['Violation_rate_EX_percent']:.2f}% | "
        f"N(EX)={result['N_EX']}"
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

    return result


# =============================================================================
# Construct sensitivity conditions
# =============================================================================

def build_unique_conditions() -> List[
    Dict[str, object]
]:
    """
    Construct a one-factor-at-a-time sensitivity analysis.

    The reference condition, threshold = 11.5% and weight = 5,
    is executed only once.
    """
    conditions: List[
        Dict[str, object]
    ] = []

    # Threshold sensitivity:
    # vary threshold while keeping C2 weight fixed at 5.
    for threshold in THRESHOLD_VALUES:
        if is_same_float(
            threshold,
            REFERENCE_THRESHOLD,
        ):
            analysis_type = "Reference"
        else:
            analysis_type = (
                "Threshold sensitivity"
            )

        conditions.append(
            {
                "analysis_type": analysis_type,
                "threshold": threshold,
                "c2_weight": (
                    REFERENCE_C2_WEIGHT
                ),
            }
        )

    # Loss-weight sensitivity:
    # vary C2 weight while keeping threshold fixed at 11.5%.
    for c2_weight in C2_WEIGHT_VALUES:
        if is_same_float(
            c2_weight,
            REFERENCE_C2_WEIGHT,
        ):
            # Reference condition was already added above.
            continue

        conditions.append(
            {
                "analysis_type": (
                    "C2-loss-weight sensitivity"
                ),
                "threshold": (
                    REFERENCE_THRESHOLD
                ),
                "c2_weight": c2_weight,
            }
        )

    return conditions


# =============================================================================
# Aggregate seed-wise results
# =============================================================================

def aggregate_seedwise_results(
    seedwise_df: pd.DataFrame,
) -> pd.DataFrame:
    grouping_columns = [
        "C2_yield_threshold_percent",
        "C2_product_loss_weight",
    ]

    grouped = seedwise_df.groupby(
        grouping_columns,
        as_index=False,
        sort=True,
    )

    aggregated_df = grouped.agg(
        Analysis=(
            "Analysis",
            "first",
        ),

        N_seeds=(
            "Seed",
            "count",
        ),

        N_TRAIN=(
            "N_TRAIN",
            "first",
        ),

        N_INT=(
            "N_INT",
            "first",
        ),

        N_EX=(
            "N_EX",
            "first",
        ),

        EX_C2y_min=(
            "EX_C2y_min",
            "first",
        ),

        EX_C2y_max=(
            "EX_C2y_max",
            "first",
        ),

        MAE_EX_mean=(
            "MAE_EX",
            "mean",
        ),

        MAE_EX_SD=(
            "MAE_EX",
            lambda values: values.std(
                ddof=SD_DDOF
            ),
        ),

        Spearman_EX_mean=(
            "Spearman_EX",
            "mean",
        ),

        Spearman_EX_SD=(
            "Spearman_EX",
            lambda values: values.std(
                ddof=SD_DDOF
            ),
        ),

        Violation_rate_EX_mean=(
            "Violation_rate_EX_percent",
            "mean",
        ),

        Violation_rate_EX_SD=(
            "Violation_rate_EX_percent",
            lambda values: values.std(
                ddof=SD_DDOF
            ),
        ),
    )

    aggregated_df[
        "MAE_EX_mean_plus_minus_SD"
    ] = aggregated_df.apply(
        lambda row: (
            f"{row['MAE_EX_mean']:.2f} ± "
            f"{row['MAE_EX_SD']:.2f}"
        ),
        axis=1,
    )

    aggregated_df[
        "Spearman_EX_mean_plus_minus_SD"
    ] = aggregated_df.apply(
        lambda row: (
            f"{row['Spearman_EX_mean']:.2f} ± "
            f"{row['Spearman_EX_SD']:.2f}"
        ),
        axis=1,
    )

    aggregated_df[
        "Violation_rate_EX_mean_plus_minus_SD"
    ] = aggregated_df.apply(
        lambda row: (
            f"{row['Violation_rate_EX_mean']:.2f} ± "
            f"{row['Violation_rate_EX_SD']:.2f}"
        ),
        axis=1,
    )

    return aggregated_df


# =============================================================================
# Build compact manuscript/SI table
# =============================================================================

def build_compact_table(
    aggregated_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a concise table for the manuscript or Supporting Information.

    The reference condition is intentionally shown in both sensitivity
    sections so that each parameter comparison is self-contained.
    """
    compact_rows: List[
        Dict[str, object]
    ] = []

    # -------------------------------------------------------------------------
    # Threshold sensitivity
    # -------------------------------------------------------------------------

    threshold_mask = np.isclose(
        aggregated_df[
            "C2_product_loss_weight"
        ].astype(float),
        REFERENCE_C2_WEIGHT,
        rtol=0.0,
        atol=1e-12,
    )

    threshold_df = (
        aggregated_df[
            threshold_mask
        ]
        .sort_values(
            "C2_yield_threshold_percent"
        )
    )

    for _, row in threshold_df.iterrows():
        compact_rows.append(
            {
                "Sensitivity parameter": (
                    "C2-yield threshold (%)"
                ),

                "Value": (
                    row[
                        "C2_yield_threshold_percent"
                    ]
                ),

                "Fixed parameter": (
                    f"C2-product loss weight = "
                    f"{REFERENCE_C2_WEIGHT:g}"
                ),

                "N_EX": int(
                    row["N_EX"]
                ),

                "EX MAE": (
                    row[
                        "MAE_EX_mean_plus_minus_SD"
                    ]
                ),

                "EX Spearman rho": (
                    row[
                        "Spearman_EX_mean_plus_minus_SD"
                    ]
                ),

                "Violation rate (%)": (
                    row[
                        "Violation_rate_EX_mean_plus_minus_SD"
                    ]
                ),
            }
        )

    # -------------------------------------------------------------------------
    # C2-product loss-weight sensitivity
    # -------------------------------------------------------------------------

    weight_mask = np.isclose(
        aggregated_df[
            "C2_yield_threshold_percent"
        ].astype(float),
        REFERENCE_THRESHOLD,
        rtol=0.0,
        atol=1e-12,
    )

    weight_df = (
        aggregated_df[
            weight_mask
        ]
        .sort_values(
            "C2_product_loss_weight"
        )
    )

    for _, row in weight_df.iterrows():
        compact_rows.append(
            {
                "Sensitivity parameter": (
                    "C2-product loss weight"
                ),

                "Value": (
                    row[
                        "C2_product_loss_weight"
                    ]
                ),

                "Fixed parameter": (
                    f"C2-yield threshold = "
                    f"{REFERENCE_THRESHOLD:g}%"
                ),

                "N_EX": int(
                    row["N_EX"]
                ),

                "EX MAE": (
                    row[
                        "MAE_EX_mean_plus_minus_SD"
                    ]
                ),

                "EX Spearman rho": (
                    row[
                        "Spearman_EX_mean_plus_minus_SD"
                    ]
                ),

                "Violation rate (%)": (
                    row[
                        "Violation_rate_EX_mean_plus_minus_SD"
                    ]
                ),
            }
        )

    return pd.DataFrame(
        compact_rows
    )


# =============================================================================
# Metadata
# =============================================================================

def save_metadata(
    conditions: List[
        Dict[str, object]
    ],
) -> None:
    metadata = {
        "purpose": (
            "Sensitivity analysis addressing "
            "reviewer Comment 1.2."
        ),

        "base_model_script": path_to_str(
            BASE_MODEL_PATH
        ),

        "analysis_design": (
            "One-factor-at-a-time sensitivity analysis"
        ),

        "threshold_sensitivity": {
            "tested_values_percent": (
                THRESHOLD_VALUES
            ),
            "fixed_C2_product_loss_weight": (
                REFERENCE_C2_WEIGHT
            ),
        },

        "C2_product_loss_weight_sensitivity": {
            "tested_values": (
                C2_WEIGHT_VALUES
            ),
            "fixed_C2_yield_threshold_percent": (
                REFERENCE_THRESHOLD
            ),
        },

        "reference_condition": {
            "C2_yield_threshold_percent": (
                REFERENCE_THRESHOLD
            ),
            "C2_product_loss_weight": (
                REFERENCE_C2_WEIGHT
            ),
        },

        "random_seeds": SEEDS,

        "number_of_seeds_per_condition": (
            len(SEEDS)
        ),

        "conditions": conditions,

        "fixed_model_hyperparameters": {
            "hidden_dim": (
                base.HIDDEN_DIM
            ),
            "learning_rate": (
                base.LEARNING_RATE
            ),
            "weight_decay": (
                base.WEIGHT_DECAY
            ),
            "epochs": (
                base.EPOCHS
            ),
            "batch_size": (
                base.BATCH_SIZE
            ),
            "reaction_set": list(
                base.SELECTED_REACTIONS
            ),
        },

        "reported_metrics": [
            "Extrapolation MAE",
            "Extrapolation Spearman correlation",
            "Extrapolation violation rate",
        ],

        "standard_deviation": {
            "type": (
                "Sample standard deviation"
            ),
            "ddof": SD_DDOF,
        },

        "outputs": {
            "seedwise_results": path_to_str(
                SEEDWISE_OUTPUT_PATH
            ),

            "aggregated_results": path_to_str(
                AGGREGATED_OUTPUT_PATH
            ),

            "compact_table": path_to_str(
                COMPACT_OUTPUT_PATH
            ),

            "metadata": path_to_str(
                METADATA_OUTPUT_PATH
            ),
        },
    }

    with open(
        METADATA_OUTPUT_PATH,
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
        "Reaction-depth threshold and "
        "C2-loss-weight sensitivity analysis"
    )

    print(
        f"Project root      : {ROOT}"
    )

    print(
        f"Base model script : "
        f"{path_to_str(BASE_MODEL_PATH)}"
    )

    print(
        f"Device            : {base.DEVICE}"
    )

    print(
        f"Seeds             : {SEEDS}"
    )

    print(
        "\nThreshold sensitivity values:"
        f" {THRESHOLD_VALUES}"
    )

    print(
        "C2 loss-weight sensitivity values:"
        f" {C2_WEIGHT_VALUES}"
    )

    metal_data_db, support_db = (
        base.load_or_build_descriptor_db()
    )

    raw_df = base.load_dataset(
        base.DATA_PATH
    )

    df_enhanced = base.add_descriptor_features(
        df=raw_df,
        metal_data_db=metal_data_db,
        support_db=support_db,
    )

    base.check_required_columns(
        df_enhanced
    )

    selected_stoichiometry = (
        base.STOICHIOMETRY_MATRIX_10RXN[
            :,
            base.SELECTED_REACTIONS,
        ]
    )

    s_tensor = torch.tensor(
        selected_stoichiometry,
        dtype=torch.float32,
        device=base.DEVICE,
    )

    conditions = (
        build_unique_conditions()
    )

    result_rows: List[
        Dict[str, object]
    ] = []

    for condition in conditions:
        threshold = float(
            condition["threshold"]
        )

        c2_weight = float(
            condition["c2_weight"]
        )

        analysis_type = str(
            condition["analysis_type"]
        )

        for seed in SEEDS:
            result = run_single_condition(
                df_enhanced=df_enhanced,
                s_tensor=s_tensor,
                threshold=threshold,
                c2_product_loss_weight=c2_weight,
                seed=seed,
                analysis_type=analysis_type,
            )

            result_rows.append(
                result
            )

            # Progressive saving protects completed runs
            # if execution is interrupted.
            pd.DataFrame(
                result_rows
            ).to_csv(
                SEEDWISE_OUTPUT_PATH,
                index=False,
            )

    seedwise_df = pd.DataFrame(
        result_rows
    )

    aggregated_df = (
        aggregate_seedwise_results(
            seedwise_df
        )
    )

    compact_df = (
        build_compact_table(
            aggregated_df
        )
    )

    seedwise_df.to_csv(
        SEEDWISE_OUTPUT_PATH,
        index=False,
    )

    aggregated_df.to_csv(
        AGGREGATED_OUTPUT_PATH,
        index=False,
    )

    compact_df.to_csv(
        COMPACT_OUTPUT_PATH,
        index=False,
    )

    save_metadata(
        conditions=conditions
    )

    print("\n" + "=" * 120)
    print("Aggregated sensitivity results")
    print("=" * 120)

    display_columns = [
        "C2_yield_threshold_percent",
        "C2_product_loss_weight",
        "N_seeds",
        "N_EX",
        "MAE_EX_mean_plus_minus_SD",
        "Spearman_EX_mean_plus_minus_SD",
        "Violation_rate_EX_mean_plus_minus_SD",
    ]

    print(
        aggregated_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 120)
    print("Compact table")
    print("=" * 120)

    print(
        compact_df.to_string(
            index=False
        )
    )

    print("\nSaved files:")

    print(
        f" - {path_to_str(SEEDWISE_OUTPUT_PATH)}"
    )

    print(
        f" - {path_to_str(AGGREGATED_OUTPUT_PATH)}"
    )

    print(
        f" - {path_to_str(COMPACT_OUTPUT_PATH)}"
    )

    print(
        f" - {path_to_str(METADATA_OUTPUT_PATH)}"
    )


if __name__ == "__main__":
    main()