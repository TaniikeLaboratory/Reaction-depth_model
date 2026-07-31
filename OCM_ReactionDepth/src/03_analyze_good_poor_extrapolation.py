"""
Good vs Poor Extrapolation Analysis
===================================

This script analyzes the difference between well-predicted and poorly predicted
extrapolation-test samples from the Reaction-depth model.

Run from project root:
    python src/03_analyze_good_poor_extrapolation.py

Input:
    outputs/ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv

Protocol:
    - Use only extrapolation-test samples.
    - Define Good group as the lowest 25% absolute C2-yield error.
    - Define Poor group as the highest 25% absolute C2-yield error.
    - Define Middle group as the remaining 50%.
    - Analyze support-wise Good/Poor fractions normalized within each support.
    - Compare predicted reaction-depth values between Good and Poor groups.

Outputs:
    Essential outputs:
        outputs/GoodPoor_EX_SupportWise_Fraction.csv
        outputs/GoodPoor_EX_ReactionDepth_Summary.csv
        figures/GoodPoor_EX_SupportWise_Fraction_BarPlot.png
        figures/GoodPoor_EX_ReactionDepth_BarPlot.png
"""

# =============================================================================
# Imports
# =============================================================================

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib as mpl


# =============================================================================
# Project paths
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

FINAL_PREDICTION_PATH = (
    OUTPUT_DIR
    / "ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv"
)

SUPPORTWISE_FRACTION_TABLE_PATH = OUTPUT_DIR / "GoodPoor_EX_SupportWise_Fraction.csv"
METALWISE_FRACTION_TABLE_PATH = OUTPUT_DIR / "GoodPoor_EX_MetalWise_Fraction.csv"
REACTION_DEPTH_SUMMARY_PATH = OUTPUT_DIR / "GoodPoor_EX_ReactionDepth_Summary.csv"

ALL_SAMPLE_TABLE_PATH = OUTPUT_DIR / "GoodPoor_EX_AllSamples_FocusedAnalysis.csv"
ERROR_SUMMARY_PATH = OUTPUT_DIR / "GoodPoor_EX_ErrorSummary.csv"
ERROR_DIRECTION_COUNT_PATH = OUTPUT_DIR / "GoodPoor_EX_ErrorDirection_Count.csv"
ERROR_DIRECTION_RATE_PATH = OUTPUT_DIR / "GoodPoor_EX_ErrorDirection_Rate.csv"

SUPPORTWISE_FIGURE_PATH = FIGURE_DIR / "GoodPoor_EX_SupportWise_Fraction_BarPlot.png"
REACTION_DEPTH_FIGURE_PATH = FIGURE_DIR / "GoodPoor_EX_ReactionDepth_BarPlot.png"


def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# Configuration
# =============================================================================

SELECTED_REACTIONS = (0, 1, 2, 3, 4)

SAVE_ALL_SAMPLE_TABLE = False
SAVE_ERROR_TABLES = False
SAVE_METALWISE_TABLE = False
SAVE_SUPPORTWISE_TABLE = True
SAVE_REACTION_DEPTH_TABLE = True
SAVE_SUPPORTWISE_PLOT = True
MAKE_REACTION_DEPTH_PLOT = True

RXN_NAME_SHORT = {
    0: "Rxn 0\nOCM to ethane",
    1: "Rxn 1\nCH4 to CO",
    2: "Rxn 2\nCH4 to CO2",
    3: "Rxn 3\nC2H6 to C2H4",
    4: "Rxn 4\nC2H4 to CO",
}


# =============================================================================
# Utility functions
# =============================================================================

def print_header(title: str, width: int = 80) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def configure_matplotlib_for_jpcl(font_size: int = 11) -> None:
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
# Analysis functions
# =============================================================================

def load_final_prediction_table(path: Path = FINAL_PREDICTION_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Final prediction file not found: {path}\n"
            "Run first: python src/01_run_reaction_depth_model.py"
        )

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    print("[Input loaded]")
    print(f"Final prediction table: {path_to_str(path)}")
    print(f"Rows                  : {len(df)}")

    return df


def prepare_extrapolation_dataframe(final_prediction_df: pd.DataFrame) -> pd.DataFrame:
    required_cols = [
        "split_type",
        "Observed C2y (%)",
        "Predicted C2y (%)",
        "Support",
        "M1",
        "M2",
        "M3",
    ]

    missing_cols = [
        col for col in required_cols
        if col not in final_prediction_df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    ex_df = final_prediction_df[
        final_prediction_df["split_type"] == "EX"
    ].copy().reset_index(drop=True)

    if len(ex_df) == 0:
        raise ValueError("No extrapolation-test samples found with split_type == 'EX'.")

    ex_df["Abs error C2y (%)"] = np.abs(
        ex_df["Predicted C2y (%)"] - ex_df["Observed C2y (%)"]
    )

    ex_df["Signed error C2y (%)"] = (
        ex_df["Predicted C2y (%)"] - ex_df["Observed C2y (%)"]
    )

    ex_df["Error direction"] = np.where(
        ex_df["Signed error C2y (%)"] > 0,
        "Overpredicted",
        "Underpredicted",
    )

    return ex_df


def assign_good_middle_poor_groups(ex_df: pd.DataFrame) -> pd.DataFrame:
    good_cutoff = ex_df["Abs error C2y (%)"].quantile(0.25)
    poor_cutoff = ex_df["Abs error C2y (%)"].quantile(0.75)

    ex_df = ex_df.copy()
    ex_df["Extrapolation quality"] = "Middle"

    ex_df.loc[
        ex_df["Abs error C2y (%)"] <= good_cutoff,
        "Extrapolation quality",
    ] = "Good"

    ex_df.loc[
        ex_df["Abs error C2y (%)"] >= poor_cutoff,
        "Extrapolation quality",
    ] = "Poor"

    print_header("[Good / Middle / Poor Extrapolation Groups]")

    print(f"EX total samples       : {len(ex_df)}")
    print(f"Good group cutoff      : Abs error <= {good_cutoff:.3f}%")
    print(f"Poor group cutoff      : Abs error >= {poor_cutoff:.3f}%")
    print(f"Good group samples     : {(ex_df['Extrapolation quality'] == 'Good').sum()}")
    print(f"Middle group samples   : {(ex_df['Extrapolation quality'] == 'Middle').sum()}")
    print(f"Poor group samples     : {(ex_df['Extrapolation quality'] == 'Poor').sum()}")

    return ex_df


def compute_error_summary(ex_df: pd.DataFrame) -> pd.DataFrame:
    error_summary_df = ex_df.groupby("Extrapolation quality")[
        [
            "Observed C2y (%)",
            "Predicted C2y (%)",
            "Abs error C2y (%)",
            "Signed error C2y (%)",
        ]
    ].agg(["mean", "median", "std", "min", "max"])

    print("\n[Error summary]")
    print(error_summary_df)

    return error_summary_df


def compute_error_direction_tables(ex_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    error_direction_count_df = pd.crosstab(
        ex_df["Extrapolation quality"],
        ex_df["Error direction"],
    )

    error_direction_rate_df = pd.crosstab(
        ex_df["Extrapolation quality"],
        ex_df["Error direction"],
        normalize="index",
    ) * 100.0

    print_header("[Error direction count]")
    print(error_direction_count_df)

    print_header("[Error direction rate (%)]")
    print(error_direction_rate_df)

    return error_direction_count_df, error_direction_rate_df


def compute_reaction_depth_summary(ex_df: pd.DataFrame) -> pd.DataFrame:
    xi_cols = [
        f"Predicted xi Rxn{rxn_idx}"
        for rxn_idx in SELECTED_REACTIONS
    ]

    missing_xi_cols = [
        col for col in xi_cols
        if col not in ex_df.columns
    ]

    if missing_xi_cols:
        raise ValueError(f"Missing reaction-depth columns: {missing_xi_cols}")

    xi_summary_rows = []

    for group_name in ["Good", "Middle", "Poor"]:
        group_df = ex_df[
            ex_df["Extrapolation quality"] == group_name
        ].copy()

        for rxn_idx, col in zip(SELECTED_REACTIONS, xi_cols):
            xi_summary_rows.append({
                "Group": group_name,
                "Reaction": f"Rxn {rxn_idx}",
                "Reaction description": RXN_NAME_SHORT[rxn_idx].replace("\n", " "),
                "Mean predicted reaction depth": group_df[col].mean(),
                "Median predicted reaction depth": group_df[col].median(),
                "Std predicted reaction depth": group_df[col].std(),
            })

    xi_summary_df = pd.DataFrame(xi_summary_rows)

    print_header("[Predicted reaction-depth summary]")
    print(xi_summary_df.to_string(index=False))

    return xi_summary_df


def compute_supportwise_fraction(ex_df: pd.DataFrame) -> pd.DataFrame:
    support_summary_rows = []

    for support in sorted(ex_df["Support"].dropna().unique()):
        support_df = ex_df[
            ex_df["Support"] == support
        ].copy()

        support_total = len(support_df)

        good_count = (
            support_df["Extrapolation quality"] == "Good"
        ).sum()

        middle_count = (
            support_df["Extrapolation quality"] == "Middle"
        ).sum()

        poor_count = (
            support_df["Extrapolation quality"] == "Poor"
        ).sum()

        support_summary_rows.append({
            "Support": support,
            "EX support total count": int(support_total),
            "Good count": int(good_count),
            "Middle count": int(middle_count),
            "Poor count": int(poor_count),
            "Good fraction within support (%)": good_count / max(support_total, 1) * 100.0,
            "Middle fraction within support (%)": middle_count / max(support_total, 1) * 100.0,
            "Poor fraction within support (%)": poor_count / max(support_total, 1) * 100.0,
            "Poor - Good fraction within support (%)": (
                poor_count / max(support_total, 1) * 100.0
                - good_count / max(support_total, 1) * 100.0
            ),
        })

    support_summary_df = pd.DataFrame(support_summary_rows)

    support_summary_df = support_summary_df.sort_values(
        "Poor - Good fraction within support (%)",
        ascending=False,
    ).reset_index(drop=True)

    print_header("[Support-wise Good/Poor fraction within each support]")
    print(support_summary_df.to_string(index=False))

    return support_summary_df


def compute_metalwise_fraction(ex_df: pd.DataFrame) -> pd.DataFrame:
    metal_summary_rows = []

    for metal_col in ["M1", "M2", "M3"]:
        if metal_col not in ex_df.columns:
            continue

        for metal in sorted(ex_df[metal_col].dropna().unique()):
            metal_df = ex_df[
                ex_df[metal_col] == metal
            ].copy()

            metal_total = len(metal_df)

            good_count = (
                metal_df["Extrapolation quality"] == "Good"
            ).sum()

            poor_count = (
                metal_df["Extrapolation quality"] == "Poor"
            ).sum()

            metal_summary_rows.append({
                "Metal position": metal_col,
                "Metal": metal,
                "EX metal total count": int(metal_total),
                "Good count": int(good_count),
                "Poor count": int(poor_count),
                "Good fraction within metal (%)": good_count / max(metal_total, 1) * 100.0,
                "Poor fraction within metal (%)": poor_count / max(metal_total, 1) * 100.0,
                "Poor - Good fraction within metal (%)": (
                    poor_count / max(metal_total, 1) * 100.0
                    - good_count / max(metal_total, 1) * 100.0
                ),
            })

    metal_summary_df = pd.DataFrame(metal_summary_rows)

    if len(metal_summary_df) > 0:
        metal_summary_df = metal_summary_df.sort_values(
            "Poor - Good fraction within metal (%)",
            ascending=False,
        ).reset_index(drop=True)

    print_header("[Metal-wise Good/Poor fraction within each metal identity]")
    print(metal_summary_df.head(30).to_string(index=False))

    return metal_summary_df


# =============================================================================
# Plotting
# =============================================================================

def plot_supportwise_fraction(
    support_summary_df: pd.DataFrame,
) -> None:
    configure_matplotlib_for_jpcl(
        font_size=11
    )

    plot_support_df = (
        support_summary_df
        .copy()
        .sort_values(
            "Poor - Good fraction within support (%)",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    x = np.arange(
        len(plot_support_df)
    )

    width = 0.36

    # Support name and the number of extrapolation samples.
    support_labels = [
        (
            f"{support}\n"
            f"(n = {int(ex_count)})"
        )
        for support, ex_count in zip(
            plot_support_df["Support"],
            plot_support_df[
                "EX support total count"
            ],
        )
    ]

    fig, ax = plt.subplots(
        figsize=(7.2, 4.8),
        dpi=300,
    )

    ax.bar(
        x - width / 2,
        plot_support_df[
            "Good fraction within support (%)"
        ],
        width,
        label="Good",
        color="#1F4E79",
        alpha=0.90,
    )

    ax.bar(
        x + width / 2,
        plot_support_df[
            "Poor fraction within support (%)"
        ],
        width,
        label="Poor",
        color="#B22222",
        alpha=0.90,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        support_labels,
        rotation=45,
        ha="right",
    )

    ax.set_xlabel("")

    ax.set_ylabel(
        "Good/Poor fraction within each support (%)"
    )

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="upper right",
    )

    ax.tick_params(
        top=False,
        right=True,
    )

    plt.tight_layout()

    plt.savefig(
        SUPPORTWISE_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nSaved figure: "
        f"{path_to_str(SUPPORTWISE_FIGURE_PATH)}"
    )


def plot_reaction_depth_summary(xi_summary_df: pd.DataFrame) -> None:
    configure_matplotlib_for_jpcl(font_size=11)

    xi_plot_good = xi_summary_df[
        xi_summary_df["Group"] == "Good"
    ].copy()

    xi_plot_poor = xi_summary_df[
        xi_summary_df["Group"] == "Poor"
    ].copy()

    rxn_labels = [
        RXN_NAME_SHORT[idx]
        for idx in SELECTED_REACTIONS
    ]

    good_means = xi_plot_good[
        "Mean predicted reaction depth"
    ].values

    poor_means = xi_plot_poor[
        "Mean predicted reaction depth"
    ].values

    x = np.arange(len(SELECTED_REACTIONS))
    width = 0.36

    fig, ax = plt.subplots(
        figsize=(6.4, 4.4),
        dpi=300,
    )

    ax.bar(
        x - width / 2,
        good_means,
        width,
        label="Good",
        color="#1F4E79",
        alpha=0.90,
    )

    ax.bar(
        x + width / 2,
        poor_means,
        width,
        label="Poor",
        color="#B22222",
        alpha=0.90,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        rxn_labels,
        rotation=30,
        ha="right",
    )

    ax.set_ylabel("Mean predicted reaction depth")

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="upper right",
    )

    ax.tick_params(
        top=False,
        right=True,
    )

    plt.tight_layout()

    plt.savefig(
        REACTION_DEPTH_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved figure: {path_to_str(REACTION_DEPTH_FIGURE_PATH)}")


# =============================================================================
# Saving
# =============================================================================

def save_analysis_outputs(
    ex_df: pd.DataFrame,
    error_summary_df: pd.DataFrame,
    error_direction_count_df: pd.DataFrame,
    error_direction_rate_df: pd.DataFrame,
    xi_summary_df: pd.DataFrame,
    support_summary_df: pd.DataFrame,
    metal_summary_df: pd.DataFrame,
) -> None:
    saved_files = []

    if SAVE_SUPPORTWISE_TABLE:
        support_summary_df.to_csv(
            SUPPORTWISE_FRACTION_TABLE_PATH,
            index=False,
        )
        saved_files.append(SUPPORTWISE_FRACTION_TABLE_PATH)

    if SAVE_REACTION_DEPTH_TABLE:
        xi_summary_df.to_csv(
            REACTION_DEPTH_SUMMARY_PATH,
            index=False,
        )
        saved_files.append(REACTION_DEPTH_SUMMARY_PATH)

    if SAVE_ALL_SAMPLE_TABLE:
        ex_df.to_csv(
            ALL_SAMPLE_TABLE_PATH,
            index=False,
        )
        saved_files.append(ALL_SAMPLE_TABLE_PATH)

    if SAVE_ERROR_TABLES:
        error_summary_df.to_csv(
            ERROR_SUMMARY_PATH,
        )
        saved_files.append(ERROR_SUMMARY_PATH)

        error_direction_count_df.to_csv(
            ERROR_DIRECTION_COUNT_PATH,
        )
        saved_files.append(ERROR_DIRECTION_COUNT_PATH)

        error_direction_rate_df.to_csv(
            ERROR_DIRECTION_RATE_PATH,
        )
        saved_files.append(ERROR_DIRECTION_RATE_PATH)

    if SAVE_METALWISE_TABLE:
        metal_summary_df.to_csv(
            METALWISE_FRACTION_TABLE_PATH,
            index=False,
        )
        saved_files.append(METALWISE_FRACTION_TABLE_PATH)

    print("\nSaved CSV files:")
    for file_path in saved_files:
        print(f" - {path_to_str(file_path)}")


# =============================================================================
# Reporting
# =============================================================================

def print_initial_protocol() -> None:
    print("Good vs Poor extrapolation analysis")
    print(f"Project root : {ROOT}")
    print(f"Input file   : {path_to_str(FINAL_PREDICTION_PATH)}")
    print(f"Output dir   : {path_to_str(OUTPUT_DIR)}")
    print(f"Figure dir   : {path_to_str(FIGURE_DIR)}")

    print("\n[Output control]")
    print(f"SAVE_ALL_SAMPLE_TABLE    : {SAVE_ALL_SAMPLE_TABLE}")
    print(f"SAVE_ERROR_TABLES        : {SAVE_ERROR_TABLES}")
    print(f"SAVE_METALWISE_TABLE     : {SAVE_METALWISE_TABLE}")
    print(f"SAVE_SUPPORTWISE_TABLE   : {SAVE_SUPPORTWISE_TABLE}")
    print(f"SAVE_REACTION_DEPTH_TABLE: {SAVE_REACTION_DEPTH_TABLE}")
    print(f"SAVE_SUPPORTWISE_PLOT    : {SAVE_SUPPORTWISE_PLOT}")
    print(f"MAKE_REACTION_DEPTH_PLOT : {MAKE_REACTION_DEPTH_PLOT}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print_initial_protocol()

    final_prediction_df = load_final_prediction_table(
        FINAL_PREDICTION_PATH
    )

    ex_df = prepare_extrapolation_dataframe(
        final_prediction_df
    )

    ex_df = assign_good_middle_poor_groups(
        ex_df
    )

    error_summary_df = compute_error_summary(
        ex_df
    )

    error_direction_count_df, error_direction_rate_df = compute_error_direction_tables(
        ex_df
    )

    xi_summary_df = compute_reaction_depth_summary(
        ex_df
    )

    support_summary_df = compute_supportwise_fraction(
        ex_df
    )

    metal_summary_df = compute_metalwise_fraction(
        ex_df
    )

    save_analysis_outputs(
        ex_df=ex_df,
        error_summary_df=error_summary_df,
        error_direction_count_df=error_direction_count_df,
        error_direction_rate_df=error_direction_rate_df,
        xi_summary_df=xi_summary_df,
        support_summary_df=support_summary_df,
        metal_summary_df=metal_summary_df,
    )

    if SAVE_SUPPORTWISE_PLOT:
        plot_supportwise_fraction(
            support_summary_df
        )

    if MAKE_REACTION_DEPTH_PLOT:
        plot_reaction_depth_summary(
            xi_summary_df
        )


if __name__ == "__main__":
    main()