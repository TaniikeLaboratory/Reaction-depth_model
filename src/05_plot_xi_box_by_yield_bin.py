"""
JPCL-Style Box Plot:
Reaction-depth Distribution by C2-Yield Bin
===========================================

This script generates a JPCL-style box plot of predicted reaction-depth
distributions grouped by observed C2-yield bins.

Run from project root:
    python src/05_plot_xi_box_by_yield_bin.py

Input:
    outputs/ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv

Essential output:
    figures/JPCL_Xi_Box_By_C2_Yield_Bin_OCM_Rxn0_4_NO_QP.png

Optional output:
    outputs/JPCL_Xi_Box_By_C2_Yield_Bin_OCM_Rxn0_4_NO_QP.csv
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

SUMMARY_CSV_PATH = OUTPUT_DIR / "JPCL_Xi_Box_By_C2_Yield_Bin_OCM_Rxn0_4_NO_QP.csv"
FIGURE_PATH = FIGURE_DIR / "JPCL_Xi_Box_By_C2_Yield_Bin_OCM_Rxn0_4_NO_QP.png"


def path_to_str(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# Configuration
# =============================================================================

SAVE_SUMMARY_CSV = False
SAVE_FIGURE = True

BIN_EDGES = [
    0,
    3,
    6,
    9,
    12,
    15,
    18,
    21,
    np.inf,
]

BIN_LABELS = [
    "0–3",
    "3–6",
    "6–9",
    "9–12",
    "12–15",
    "15–18",
    "18–21",
    ">21",
]

SELECTED_REACTIONS = (0, 1, 2, 3, 4)

XI_COLS = [
    f"Predicted xi Rxn{rxn_idx}"
    for rxn_idx in SELECTED_REACTIONS
]

RXN_NAMES = [
    "Rxn 0: OCM to ethane",
    "Rxn 1: Incomplete oxidation of methane to CO",
    "Rxn 2: Complete oxidation of methane",
    "Rxn 3: Oxidative dehydrogenation of ethane",
    "Rxn 4: Incomplete oxidation of ethylene to CO",
]

REQUIRED_COLUMNS = [
    "Observed C2y (%)",
] + XI_COLS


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
# Loading and table construction
# =============================================================================

def load_final_prediction_table(path: Path = FINAL_PREDICTION_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Final prediction file not found: {path}\n"
            "Run first: python src/01_run_reaction_depth_model.py"
        )

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    missing_cols = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print("[Input loaded]")
    print(f"Final prediction table: {path_to_str(path)}")
    print(f"Rows                  : {len(df)}")

    return df


def extract_yield_and_xi_from_prediction_df(
    final_prediction_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    y_all = final_prediction_df["Observed C2y (%)"].values.astype(float)

    xi_all = final_prediction_df[XI_COLS].values.astype(float)

    return y_all, xi_all


def build_xi_summary_table(
    y_all: np.ndarray,
    xi_all: np.ndarray,
    bin_ids: pd.Series,
) -> pd.DataFrame:
    if xi_all.shape[1] != len(RXN_NAMES):
        raise ValueError(
            f"xi dimension mismatch: xi_all.shape[1] = {xi_all.shape[1]}, "
            f"but expected {len(RXN_NAMES)} reactions for Rxn 0–4."
        )

    summary_rows = []

    for rxn_idx in range(xi_all.shape[1]):
        for bin_label in BIN_LABELS:
            mask = bin_ids == bin_label
            vals = xi_all[mask, rxn_idx]

            vals = vals[
                ~np.isnan(vals)
            ]

            if len(vals) > 0:
                mean_val = np.mean(vals)
                median_val = np.median(vals)

                sd_val = (
                    np.std(vals, ddof=1)
                    if len(vals) > 1
                    else 0.0
                )

                sem_val = (
                    sd_val / np.sqrt(len(vals))
                    if len(vals) > 1
                    else 0.0
                )

                q1_val = np.percentile(vals, 25)
                q3_val = np.percentile(vals, 75)
                iqr_val = q3_val - q1_val

                min_val = np.min(vals)
                max_val = np.max(vals)

                n_val = len(vals)

            else:
                mean_val = np.nan
                median_val = np.nan
                sd_val = np.nan
                sem_val = np.nan
                q1_val = np.nan
                q3_val = np.nan
                iqr_val = np.nan
                min_val = np.nan
                max_val = np.nan
                n_val = 0

            summary_rows.append({
                "Reaction": RXN_NAMES[rxn_idx],
                "C2 yield bin (%)": bin_label,
                "Mean xi": mean_val,
                "Median xi": median_val,
                "SD xi": sd_val,
                "SEM xi": sem_val,
                "Q1 xi": q1_val,
                "Q3 xi": q3_val,
                "IQR xi": iqr_val,
                "Min xi": min_val,
                "Max xi": max_val,
                "N": n_val,
            })

    return pd.DataFrame(summary_rows)


# =============================================================================
# Plotting
# =============================================================================

def plot_xi_boxplot(
    xi_all: np.ndarray,
    bin_ids: pd.Series,
) -> None:
    configure_matplotlib_for_jpcl(font_size=12)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 7.2),
        dpi=300,
    )

    axes = axes.flatten()

    box_colors = [
        "#DCEAF7",
        "#C6DBEF",
        "#9ECAE1",
        "#6BAED6",
        "#4292C6",
        "#2171B5",
        "#08519C",
        "#08306B",
    ]

    x = np.arange(
        len(BIN_LABELS)
    )

    for i, ax in enumerate(axes):
        if i >= len(RXN_NAMES):
            ax.axis("off")
            continue

        data_for_boxes = []

        for bin_label in BIN_LABELS:
            mask = bin_ids == bin_label
            vals = xi_all[mask, i]

            vals = vals[
                ~np.isnan(vals)
            ]

            if len(vals) == 0:
                vals = np.array([np.nan])

            data_for_boxes.append(vals)

        bp = ax.boxplot(
            data_for_boxes,
            positions=x,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(
                color="black",
                linewidth=1.2,
            ),
            whiskerprops=dict(
                color="black",
                linewidth=0.8,
            ),
            capprops=dict(
                color="black",
                linewidth=0.8,
            ),
            boxprops=dict(
                color="black",
                linewidth=0.8,
            ),
        )

        for patch, color in zip(
            bp["boxes"],
            box_colors,
        ):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)

        means = [
            np.nanmean(vals)
            if np.sum(~np.isnan(vals)) > 0
            else np.nan
            for vals in data_for_boxes
        ]

        ax.scatter(
            x,
            means,
            color="black",
            s=18,
            zorder=4,
            marker="o",
        )

        ax.set_title(
            RXN_NAMES[i],
            fontsize=11.5,
            pad=8,
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            BIN_LABELS,
            rotation=30,
            ha="right",
            fontsize=9.5,
        )

        ax.tick_params(
            axis="y",
            labelsize=9.5,
            top=True,
            right=True,
        )

        ax.tick_params(
            axis="x",
            top=True,
            right=True,
        )

        if i % 3 == 0:
            ax.set_ylabel(
                r"Reaction-depth ($\xi_j$)",
                fontsize=11,
            )

        if i >= 3:
            ax.set_xlabel(
                r"$\mathrm{C_2}$ yield range (%)",
                fontsize=11,
            )

        ax.grid(False)

    plt.tight_layout()

    if SAVE_FIGURE:
        plt.savefig(
            FIGURE_PATH,
            dpi=300,
            bbox_inches="tight",
        )
        print(f"Saved figure: {path_to_str(FIGURE_PATH)}")

    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print_header("[JPCL-style xi box plot by observed C2-yield bin]")

    print(f"Project root : {ROOT}")
    print(f"Input file   : {path_to_str(FINAL_PREDICTION_PATH)}")
    print(f"Output dir   : {path_to_str(OUTPUT_DIR)}")
    print(f"Figure dir   : {path_to_str(FIGURE_DIR)}")

    final_prediction_df = load_final_prediction_table(
        FINAL_PREDICTION_PATH
    )

    y_all, xi_all = extract_yield_and_xi_from_prediction_df(
        final_prediction_df
    )

    bin_ids = pd.cut(
        y_all,
        bins=BIN_EDGES,
        labels=BIN_LABELS,
        right=False,
        include_lowest=True,
    )

    df_xi_bin_summary = build_xi_summary_table(
        y_all=y_all,
        xi_all=xi_all,
        bin_ids=bin_ids,
    )

    print_header("[C2-yield bin counts]")
    print(pd.Series(bin_ids).value_counts().sort_index().to_string())

    print_header("[Reaction-depth summary by C2-yield bin]")
    print(df_xi_bin_summary.to_string(index=False))

    if SAVE_SUMMARY_CSV:
        df_xi_bin_summary.to_csv(
            SUMMARY_CSV_PATH,
            index=False,
        )
        print(f"Saved summary CSV: {path_to_str(SUMMARY_CSV_PATH)}")

    plot_xi_boxplot(
        xi_all=xi_all,
        bin_ids=bin_ids,
    )


if __name__ == "__main__":
    main()