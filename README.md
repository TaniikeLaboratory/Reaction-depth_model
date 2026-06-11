# Reaction-Depth Learning for OCM Catalyst Extrapolation

This repository contains code and supporting files for reaction-depth-based machine learning analysis of oxidative coupling of methane (OCM) catalyst data.

The workflow includes:

- Reaction-depth model training
- Direct-yield baseline comparison
- Good/Poor extrapolation analysis
- Independent NNLS reaction-depth inference
- kNN overlap analysis
- Reaction-network validity tests

## Repository structure

OCM_ReactionDepth/
├── README.md
├── requirements.txt
├── environment.yml
├── LICENSE
├── CITATION.cff
├── .gitignore
├── data/        # Input dataset and fixed descriptor snapshots
├── src/         # Reproducible Python scripts
├── outputs/     # Generated result tables, predictions, and metadata files
└── figures/     # Generated figures

## Requirements

The required Python packages are listed in requirements.txt.

To install them with pip:

bash pip install -r requirements.txt 

Alternatively, create a conda environment using environment.yml:

bash conda env create -f environment.yml conda activate ocm-reaction-depth python -m ipykernel install --user --name ocm-reaction-depth --display-name "ocm-reaction-depth" 

## Required input files

Place the following files in the data/ directory:

text catalyst_data.csv MP_metal_descriptor_snapshot_FIXED.csv MP_support_descriptor_snapshot_FIXED.csv 

The descriptor snapshot files are used to ensure reproducibility and avoid changes caused by future updates to external descriptor sources.

## Main workflow

Run the scripts in src/ sequentially from the project root directory:

python src/01_run_reaction_depth_model.py 
python src/02_run_direct_yield_baselines.py 
python src/03_analyze_good_poor_extrapolation.py 
python src/04_analyze_independent_xi_overlap.py 
python src/05_plot_xi_box_by_yield_bin.py p
ython src/06_network_validity_test.py 

The scripts perform the following analyses:

1. 01_run_reaction_depth_model.py  
   Trains the reaction-depth model using the fixed descriptor snapshots and the observed C2-	yield-based train/test split.

2. 02_run_direct_yield_baselines.py  
   Trains direct-yield baseline models and compares their extrapolation performance with the                   reaction-depth model.

3. 03_analyze_good_poor_extrapolation.py  
   Analyzes good and poor extrapolation cases in the high-yield test regime.

4. 04_analyze_independent_xi_overlap.py  
   Independently infers reaction-depth variables using NNLS and evaluates kNN overlap between the training, interpolation-test, and extrapolation-test sets.

5. 05_plot_xi_box_by_yield_bin.py  
   Generates the reaction-depth distribution plot grouped by observed C2-yield bins.

6. 06_network_validity_test.py  
   Tests alternative reaction networks to evaluate the importance of using a chemically appropriate reaction set.

The generated result tables, prediction files, metadata files, and figures are saved in the outputs/ and figures/ directories.

## Data split protocol

The data split is based on the experimentally observed C2 yield.

text Low-yield data:  C2y <= 11.5% High-yield data: C2y > 11.5% 

The low-yield data are split into training and interpolation-test sets.

text Training set:           90% of low-yield data Interpolation test set: 10% of low-yield data Extrapolation test set: all high-yield data 

No high-yield data are used for training, validation, hyperparameter tuning, standardization, or model selection.

## Reaction-depth model

The reaction-depth model predicts latent reaction-depth variables and reconstructs outlet flows using a predefined stoichiometric matrix.

Species order:

text [CH4, O2, CO, CO2, C2H6, C2H4, H2, H2O] 

Representative OCM reaction set:

text Rxn 0: OCM to ethane Rxn 1: Incomplete oxidation of methane to CO Rxn 2: Complete oxidation of methane Rxn 3: Oxidative dehydrogenation of ethane Rxn 4: Incomplete oxidation of ethylene to CO 

The model is trained using outlet flows derived from experimentally observed conversion and yield values. The loss is applied only to observed carbon-containing species:

text CH4, CO, CO2, C2H6, C2H4 

## Direct-yield baselines

The following direct-yield baseline models are included:

text Random Forest XGBoost Ridge Regression Polynomial Ridge Regression 

All baseline models use fixed hyperparameters. No high-yield data are used for model selection.

## Independent NNLS reaction-depth inference

Independent reaction-depth values are inferred from experimental inlet/outlet flows using nonnegative least squares (NNLS).

Only observed carbon species are used in the NNLS fitting:

text CH4, CO, CO2, C2H6, C2H4 

Unobserved outlet species are not used for NNLS fitting:

text O2, H2, H2O 

## kNN overlap analysis

The overlap analysis compares low-yield training data, low-yield interpolation-test data, and high-yield extrapolation-test data in three spaces:

text Yield space Input feature space Inferred reaction-depth space 

Distances are computed using Euclidean k-nearest-neighbor distances with k = 5.

Normalized distances are obtained by dividing by the mean train self-kNN distance in each space.

## Output files

Generated outputs are written to the working directory or to outputs/ depending on the notebook settings.

Typical essential outputs include:

text ReactionDepth_NO_QP_FixedParams_ObservedC2y_NoReg_NoDropout_Summary.csv ReactionDepth_FinalPredictions_ObservedC2y_NO_QP_FixedParams_NoReg_NoDropout.csv FixedDefault_DirectYield_Baseline_Comparison_FIXED_DESCRIPTOR.csv GoodPoor_EX_SupportWise_Fraction.csv GoodPoor_EX_ReactionDepth_Summary.csv Overlap_kNN_Distance_Normalized_Summary_InferredXi_OCM01234_FIXED_DESCRIPTOR.csv JPCL_Overlap_kNN_Distance_InferredXi_OCM01234_2panel_FIXED_DESCRIPTOR.png 

Most generated files are ignored by .gitignore to keep the repository clean.

## Reproducibility

The workflow uses:

text Random seed: 42 Descriptor snapshots: fixed Split basis: observed C2 yield High-yield data for training/tuning: not used 

For maximum reproducibility, CPU execution is recommended.

## Citation

If you use this code or workflow, please cite the associated paper.

Citation information is provided in:

text CITATION.cff 

## License

This project is released under the MIT License.

See the LICENSE file for details.