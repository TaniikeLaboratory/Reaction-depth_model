# Reaction-Depth Learning for OCM Catalyst Extrapolation

This repository contains the dataset, fixed descriptor tables, source documentation, and Python scripts used for reaction-depth-based machine-learning analysis of oxidative coupling of methane (OCM) catalyst data.

The workflow includes:

- Reaction-depth model training
- Direct-yield baseline comparison
- Good/Poor extrapolation analysis
- Independent NNLS reaction-depth inference
- k-nearest-neighbor overlap analysis
- Reaction-network validity tests
- Random-seed robustness analysis
- C2-yield threshold and loss-weight sensitivity analysis

## Repository structure

```text
OCM_ReactionDepth/
├── README.md
├── requirements.txt
├── environment.yml
├── LICENSE
├── CITATION
├── data/
│   ├── catalyst_data.csv
│   ├── MP_metal_descriptor_snapshot_FIXED.csv
│   ├── MP_support_descriptor_snapshot_FIXED.csv
│   ├── descriptor_sources_and_manual_assignments.csv
│   └── data_split_seed42_threshold11.5.csv
├── src/
│   ├── 01_run_reaction_depth_model.py
│   ├── 02_run_direct_yield_baselines.py
│   ├── 03_analyze_good_poor_extrapolation.py
│   ├── 04_analyze_inferred_xi_overlap.py
│   ├── 05_plot_xi_box_by_yield_bin.py
│   ├── 06_network_validity_test.py
│   ├── 07_export_main_data_split.py
│   ├── run_reaction_depth_multiseed.py
│   └── run_reaction_depth_sensitivity.py
├── outputs/
└── figures/
```

Local environment and cache directories, including `clean_env/` and `__pycache__/`, are not part of the reproducibility package and should be excluded from the public repository.

## Requirements

The required Python packages are listed in `requirements.txt`.

Install them using pip:

```bash
pip install -r requirements.txt
```

Alternatively, create the provided conda environment:

```bash
conda env create -f environment.yml
conda activate ocm-reaction-depth
python -m ipykernel install \
    --user \
    --name ocm-reaction-depth \
    --display-name "ocm-reaction-depth"
```

## Input data and descriptor files

The following files are provided in the `data/` directory:

```text
data/catalyst_data.csv
data/MP_metal_descriptor_snapshot_FIXED.csv
data/MP_support_descriptor_snapshot_FIXED.csv
data/descriptor_sources_and_manual_assignments.csv
data/data_split_seed42_threshold11.5.csv
```

### Catalyst dataset

`data/catalyst_data.csv` contains the OCM catalyst and reaction-condition dataset used in this study.

### Complete descriptor tables

The complete metal and support descriptor tables used in all reported calculations are provided in:

```text
data/MP_metal_descriptor_snapshot_FIXED.csv
data/MP_support_descriptor_snapshot_FIXED.csv
```

The metal and support descriptors were obtained through the Materials Project API and saved as fixed CSV snapshots before model training.

The scripts use these fixed snapshots rather than live API queries, preventing changes caused by future database updates.

### Descriptor sources and manually assigned values

The descriptor sources, manually assigned support values, assignment procedures, and corresponding references are documented in:

```text
data/descriptor_sources_and_manual_assignments.csv
```

The manually assigned values were fixed before model training and used consistently in all reported analyses.

### Fixed row-level data split

The exact row-level TRAIN, INT, and EX assignments used for the main analysis are provided in:

```text
data/data_split_seed42_threshold11.5.csv
```

The file includes the original data-row identifier, observed C2 yield, assigned split type, C2-yield threshold, and random seed.

The split file can be regenerated using:

```bash
python src/07_export_main_data_split.py
```

## Main workflow

Run the following scripts from the project root directory:

```bash
python src/01_run_reaction_depth_model.py
python src/02_run_direct_yield_baselines.py
python src/03_analyze_good_poor_extrapolation.py
python src/04_analyze_inferred_xi_overlap.py
python src/05_plot_xi_box_by_yield_bin.py
python src/06_network_validity_test.py
```

The scripts perform the following analyses:

1. **`01_run_reaction_depth_model.py`**  
   Trains the reaction-depth model using the fixed descriptor snapshots and the observed-C2-yield-based TRAIN/INT/EX split.

2. **`02_run_direct_yield_baselines.py`**  
   Trains direct-yield baseline models and compares their extrapolation performance with that of the reaction-depth model.

3. **`03_analyze_good_poor_extrapolation.py`**  
   Analyzes well-predicted and poorly predicted samples in the extrapolation-test set and generates the support-wise analysis used in Figure S1.

4. **`04_analyze_inferred_xi_overlap.py`**  
   Independently infers reaction-depth variables using nonnegative least squares and evaluates k-nearest-neighbor overlap among the training, interpolation-test, and extrapolation-test sets.

5. **`05_plot_xi_box_by_yield_bin.py`**  
   Generates reaction-depth distributions grouped by experimentally observed C2-yield bins.

6. **`06_network_validity_test.py`**  
   Evaluates alternative reaction sets and examines the dependence of reconstructed-flow consistency on the predefined reaction network.

Generated result tables and metadata files are saved in `outputs/`, and generated figures are saved in `figures/`.

## Robustness and sensitivity analyses

The following scripts reproduce the additional analyses performed during revision:

```bash
python src/run_reaction_depth_multiseed.py
python src/run_reaction_depth_sensitivity.py
```

- **`run_reaction_depth_multiseed.py`** repeats the reaction-depth model analysis using 10 random seeds.
- **`run_reaction_depth_sensitivity.py`** examines alternative C2-yield thresholds and C2-product loss weights using three random seeds per condition.

## Data split protocol

The data split is based on the experimentally observed C2 yield:

```text
Low-yield data:  C2y <= 11.5%
High-yield data: C2y > 11.5%
```

The low-yield samples are divided into training and interpolation-test sets using random seed 42:

```text
Training set:           90% of the low-yield data
Interpolation-test set: 10% of the low-yield data
Extrapolation-test set: all high-yield data
```

The resulting main-analysis split contains:

```text
TRAIN: 10,574 samples
INT:    1,175 samples
EX:       959 samples
Total: 12,708 samples
```

No high-yield samples are used for model training, feature standardization, hyperparameter selection, or model selection.

## Reaction-depth model

The reaction-depth model predicts model-dependent latent reaction-depth variables and reconstructs outlet flows using a predefined stoichiometric matrix.

Species order:

```text
[CH4, O2, CO, CO2, C2H6, C2H4, H2, H2O]
```

Representative OCM reaction set:

```text
Rxn 0: OCM to ethane
Rxn 1: Incomplete oxidation of methane to CO
Rxn 2: Complete oxidation of methane
Rxn 3: Oxidative dehydrogenation of ethane
Rxn 4: Incomplete oxidation of ethylene to CO
```

The model is trained using outlet flows reconstructed from experimentally observed conversion and yield values.

The supervised flow-reconstruction loss is applied to the observed carbon-containing species:

```text
CH4, CO, CO2, C2H6, C2H4
```

The predicted reaction-depth variables are model-dependent latent coordinates and should not be interpreted as uniquely identified elementary reaction rates or mechanistic reaction extents.

## Direct-yield baselines

The following direct-yield baseline models are included:

```text
Random Forest
XGBoost
Ridge Regression
Polynomial Ridge Regression
```

All baseline models use fixed hyperparameters. High-yield samples are not used for model selection.

## Independent NNLS reaction-depth inference

Independent reaction-depth coordinates are inferred from experimental inlet and outlet flows using nonnegative least squares.

Only observed carbon-containing species are included in the NNLS fitting:

```text
CH4, CO, CO2, C2H6, C2H4
```

The following unobserved outlet species are not included in the NNLS fitting:

```text
O2, H2, H2O
```

These independently inferred coordinates are used for diagnostic overlap analysis and are distinct from the reaction-depth variables predicted by the neural network.

## k-nearest-neighbor overlap analysis

The overlap analysis compares the training, interpolation-test, and extrapolation-test samples in three spaces:

```text
Yield space
Input-feature space
Independently inferred reaction-depth space
```

Distances are calculated using Euclidean k-nearest-neighbor distances with `k = 5`.

The normalized distance in each space is obtained by dividing the test-to-training distance by the mean training self-neighbor distance in the same space.

## Output files

Typical essential outputs include:

```text
outputs/ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Summary.csv
outputs/ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv
outputs/FixedDefault_DirectYield_Baseline_Comparison_FIXED_DESCRIPTOR.csv
outputs/GoodPoor_EX_SupportWise_Fraction.csv
outputs/GoodPoor_EX_ReactionDepth_Summary.csv
outputs/Overlap_kNN_Distance_Normalized_Summary_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv
figures/JPCL_Overlap_kNN_Distance_InferredXi_OCM01234_2panel_FIXED_DESCRIPTOR.png
```

Most generated outputs are excluded through `.gitignore` to keep the repository concise. They can be regenerated using the scripts provided in `src/`.

## Reproducibility

The main workflow uses:

```text
Random seed: 42
C2-yield threshold: 11.5%
Descriptor snapshots: fixed
Split basis: experimentally observed C2 yield
High-yield data used for training or tuning: no
```

For maximum numerical reproducibility, CPU execution is recommended.

## Citation

Please cite the associated article when using this code or workflow.

Citation information is provided in:

```text
CITATION
```

## License

This project is released under the MIT License.

See `LICENSE` for details.