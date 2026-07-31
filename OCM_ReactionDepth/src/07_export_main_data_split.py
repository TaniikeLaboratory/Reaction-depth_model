"""
Export the Exact Row-Level Data Split Used in the Main Analysis
===============================================================

Run from the project root:

    python src/07_export_main_data_split.py

Input:
    data/catalyst_data.csv

Output:
    data/data_split_seed42_threshold11.5.csv

Split protocol:
    TRAIN: 90% of samples with observed C2y <= 11.5%
    INT:   10% of samples with observed C2y <= 11.5%
    EX:    All samples with observed C2y > 11.5%

The TRAIN/INT split uses random seed 42.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# =============================================================================
# Paths and configuration
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "catalyst_data.csv"
)

OUTPUT_PATH = (
    ROOT
    / "data"
    / "data_split_seed42_threshold11.5.csv"
)

TARGET_COLUMN = "C2y"

C2_YIELD_THRESHOLD = 11.5
RANDOM_SEED = 42
INT_FRACTION = 0.10

# Expected sample counts reported in the manuscript.
EXPECTED_TOTAL = 12708
EXPECTED_TRAIN = 10574
EXPECTED_INT = 1175
EXPECTED_EX = 959


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH
    )

    # Match the column-name handling used in the main analysis.
    df.columns = (
        df.columns
        .str.strip()
    )

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Required target column '{TARGET_COLUMN}' was not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="raise",
    )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            f"Missing values were found in '{TARGET_COLUMN}'."
        )

    # Preserve the exact position of every row in catalyst_data.csv.
    df = df.copy()

    df.insert(
        0,
        "source_row_id",
        np.arange(
            len(df),
            dtype=int,
        ),
    )

    # Human-readable row number excluding the CSV header.
    df.insert(
        1,
        "source_data_row",
        np.arange(
            1,
            len(df) + 1,
            dtype=int,
        ),
    )

    low_yield_df = df[
        df[TARGET_COLUMN]
        <= C2_YIELD_THRESHOLD
    ].copy()

    ex_df = df[
        df[TARGET_COLUMN]
        > C2_YIELD_THRESHOLD
    ].copy()

    # This call must remain identical to the main model split.
    train_df, int_df = train_test_split(
        low_yield_df,
        test_size=INT_FRACTION,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    split_type = pd.Series(
        index=df.index,
        dtype="object",
    )

    split_type.loc[
        train_df.index
    ] = "TRAIN"

    split_type.loc[
        int_df.index
    ] = "INT"

    split_type.loc[
        ex_df.index
    ] = "EX"

    if split_type.isna().any():
        missing_indices = (
            split_type[
                split_type.isna()
            ]
            .index
            .tolist()
        )

        raise RuntimeError(
            "Some rows were not assigned to a split: "
            f"{missing_indices[:10]}"
        )

    output_df = pd.DataFrame({
        "source_row_id": (
            df["source_row_id"]
        ),
        "source_data_row": (
            df["source_data_row"]
        ),
        "Observed C2y (%)": (
            df[TARGET_COLUMN]
        ),
        "split_type": (
            split_type
        ),
        "C2_yield_threshold (%)": (
            C2_YIELD_THRESHOLD
        ),
        "random_seed": (
            RANDOM_SEED
        ),
    })

    # Include useful sample-identification columns when available.
    identifier_columns = [
        "Name",
        "Support",
        "M1",
        "M2",
        "M3",
    ]

    insertion_position = 2

    for column in identifier_columns:
        if column in df.columns:
            output_df.insert(
                insertion_position,
                column,
                df[column],
            )

            insertion_position += 1

    split_counts = (
        output_df["split_type"]
        .value_counts()
        .to_dict()
    )

    actual_train = int(
        split_counts.get(
            "TRAIN",
            0,
        )
    )

    actual_int = int(
        split_counts.get(
            "INT",
            0,
        )
    )

    actual_ex = int(
        split_counts.get(
            "EX",
            0,
        )
    )

    # Verify that the exported split matches the manuscript analysis.
    expected_counts = {
        "Total": EXPECTED_TOTAL,
        "TRAIN": EXPECTED_TRAIN,
        "INT": EXPECTED_INT,
        "EX": EXPECTED_EX,
    }

    actual_counts = {
        "Total": len(output_df),
        "TRAIN": actual_train,
        "INT": actual_int,
        "EX": actual_ex,
    }

    if actual_counts != expected_counts:
        raise RuntimeError(
            "The generated split does not match the expected "
            "main-analysis sample counts.\n"
            f"Expected: {expected_counts}\n"
            f"Actual:   {actual_counts}\n"
            "Check whether catalyst_data.csv or the splitting "
            "procedure differs from the main model script."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "Main-analysis data split exported successfully."
    )

    print(
        f"Input     : {DATA_PATH.relative_to(ROOT)}"
    )

    print(
        f"Output    : {OUTPUT_PATH.relative_to(ROOT)}"
    )

    print(
        f"Threshold : {C2_YIELD_THRESHOLD}%"
    )

    print(
        f"Seed      : {RANDOM_SEED}"
    )

    print(
        f"TRAIN     : {actual_train}"
    )

    print(
        f"INT       : {actual_int}"
    )

    print(
        f"EX        : {actual_ex}"
    )

    print(
        f"Total     : {len(output_df)}"
    )


if __name__ == "__main__":
    main()