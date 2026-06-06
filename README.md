````markdown
# Inter-Hammett and Error-Centred Reliability Analysis Extension

This repository contains the reference implementation of the published
**Inter-Hammett** framework and its subsequent **error-centred reliability
analysis extension**.

The original Inter-Hammett workflow was developed to predict Hammett
substituent constants while retaining interpretable, human-readable rules.
The extended workflow investigates a complementary scientific question:

> Where, how, and why do different machine-learning and deep-learning
> models fail when predicting Hammett substituent constants?

The extension evaluates compound-level residuals, consensus hard cases,
cross-model error overlap, substitution-position effects, electronic-regime
effects, nearest-training similarity, scaffold-level patterns, exploratory
fragment enrichment, and deep-learning seed stability.

The code was implemented and tested on a Linux operating system.

---

## Repository Structure

```text
hammett_error/
├── 1_Generate_features.py
├── 2_Inter-hammet_train_and_evaluate.py
├── train_classical_rulefit_error_analysis.py
├── train_deep_learning_error_analysis_v2.py
├── train_deep_learning_error_analysis_v4_optimized.py
├── Convert_3D_structures_into_SMILES.py
├── Convert_SMILES_to_3D_structure.py
├── convert_3D_structure_to_smiles_openbabel.py
├── convert_smiles_to_mol2_with_openbabel.py
├── data.csv
├── extra_data_ready.csv
├── type_c.csv
├── type_m.csv
├── type_p.csv
├── environment.yml
├── requirements.txt
├── bin/
│   └── cdk.jar
└── case_study/
    ├── case_study.py
    └── case_study_predictions.csv
````

---

# 1. Environment Setup

An Anaconda environment file is provided for reproducibility.

If Anaconda is not installed, Miniconda can be obtained from:

https://docs.conda.io/en/latest/miniconda.html

Create and activate the environment:

```bash
conda env create -n inter_hammet -f environment.yml
conda activate inter_hammet
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The error-analysis extension additionally requires RuleFit. The current
GitHub implementation should be installed because the older PyPI release
may not support all required parameters:

```bash
pip uninstall -y rulefit
pip install git+https://github.com/christophM/rulefit.git
```

For the deep-learning optimisation workflow, ensure that TensorFlow and
Optuna are installed:

```bash
pip install tensorflow optuna
```

For the structural error analyses, ensure that RDKit and SciPy are
available:

```bash
conda install -c conda-forge rdkit scipy
```

---

# 2. Original Inter-Hammett Workflow

The original Inter-Hammett implementation consists of two principal
steps.

## Step 1: Generate molecular features

```bash
python 1_Generate_features.py
```

## Step 2: Train and evaluate the interpretable Inter-Hammett model

```bash
python 2_Inter-hammet_train_and_evaluate.py
```

The original Inter-Hammett framework uses molecular descriptors and a
RuleFit regression core to produce interpretable Hammett-constant
predictions.

---

# 3. Error-Centred Reliability Analysis Extension

The extended workflow evaluates interpretable models, classical
machine-learning models, stacking ensembles, hybrid models, fixed
deep-learning architectures, Optuna-optimised neural networks, and
validation-selected multi-seed ensembles.

The scripts use the same held-out test partition and the same fixed
descriptor panel to support controlled cross-model comparison.

## 3.1. Classical Models, RuleFit Ablations, and Structural Error Analysis

Run:

```bash
python train_classical_rulefit_error_analysis.py \
  --data extra_data_ready.csv \
  --outdir outputs_classical
```

This workflow trains and evaluates:

* RuleFit reference model;
* Extra Trees;
* XGBoost;
* LightGBM;
* Gradient Boosting;
* CatBoost;
* cumulative RuleFit-centred equal-weight ablations;
* Ridge-based stacking ensemble;
* fixed 50:50 RuleFit--stacking hybrid.

It also generates:

* held-out performance metrics;
* compound-level predictions;
* signed residuals;
* absolute-error tables;
* worst-predicted compounds;
* consensus hard cases;
* pairwise hard-case Jaccard overlaps;
* pairwise absolute-error Spearman correlations;
* error stratification by Hammett-constant range;
* error stratification by meta and para substitution patterns;
* nearest-training Morgan-fingerprint similarity analysis;
* Bemis--Murcko scaffold analysis;
* Butina clustering of difficult compounds;
* exploratory BRICS-fragment enrichment analysis;
* saved preprocessing objects;
* trained model artefacts;
* figures used in the manuscript and Supporting Information.

The classical workflow must be executed before the optimised
deep-learning workflow because it creates the preprocessing bundle used
by the neural-network script.

---

## 3.2. Optimised Deep-Learning Workflow

Run:

```bash
python train_deep_learning_error_analysis_v4_optimized.py \
  --bundle outputs_classical/preprocessing_bundle.joblib \
  --outdir outputs_deep_learning_v4_extended \
  --optuna-trials 100 \
  --objective-repeats 5 \
  --final-seeds 15 \
  --top-k-seeds 7 \
  --epochs 800 \
  --patience 90
```

This workflow performs:

* fixed deep-learning capacity analysis;
* train-only Optuna hyperparameter optimisation;
* repeated train--validation evaluation;
* retraining of the selected architecture across multiple random seeds;
* validation-based seed ranking;
* construction of a top-seven-seed neural ensemble;
* construction of an all-seed diagnostic ensemble;
* seed-stability analysis;
* compound-level residual analysis;
* consensus-hard-case analysis;
* error-overlap analysis;
* structural reliability analysis;
* saved Keras models;
* saved prediction tables;
* saved figures.

The primary optimised neural model is:

```text
DL_Tuned_TopKSeed_Ensemble
```

The ensemble members are selected exclusively using validation RMSE
within the training partition. The held-out test set is used only for
final descriptive evaluation.

The following model is retained for diagnostic comparison:

```text
DL_Tuned_AllSeed_Ensemble_DIAGNOSTIC
```

Individual seed replicas are also saved to quantify optimisation
sensitivity. They should not be selected using held-out test
performance.

---

## 3.3. Optional Fixed Deep-Learning Reference Workflow

An earlier fixed-architecture deep-learning workflow is also retained:

```bash
python train_deep_learning_error_analysis_v2.py \
  --bundle outputs_classical/preprocessing_bundle.joblib \
  --outdir outputs_deep_learning_v2
```

This script is included for reference and comparison. The optimised
`v4` workflow should be used for the final reliability-analysis
manuscript.

---

# 4. Input Data

The original dataset was obtained from:

> Saini, Vaneet, and Ranjeet Kumar.
> “Leveraging graph neural networks to predict Hammett’s constants for
> benzoic acid derivatives.”
> *Artificial Intelligence Chemistry* 2.2 (2024): 100079.

Article:

https://www.sciencedirect.com/science/article/pii/S294974772400037X

Original repository:

https://github.com/v-saini/hammet-gnn

The extended workflows use:

```text
extra_data_ready.csv
```

The input file must contain:

* an experimental Hammett constant target column;
* a SMILES column;
* positional metadata identifying meta and para compounds;
* the fixed molecular-descriptor panel used for model training.

---

# 5. Reproducibility Protocol

The extended workflows follow a leakage-safe evaluation design.

All data-dependent preprocessing operations are fitted using the
training partition only:

```text
train--test split
        ↓
training-set median imputation
        ↓
training-set scaling
        ↓
application of fitted transformations to the held-out test set
        ↓
model fitting and train-only model selection
        ↓
final descriptive evaluation on the untouched held-out test set
```

The held-out test partition is not used for:

* preprocessing fitting;
* feature selection;
* hyperparameter optimisation;
* seed selection;
* ensemble-member selection.

This design supports controlled comparison across RuleFit, classical
machine-learning models, stacking ensembles, hybrid models, and
deep-learning architectures.

---

# 6. Main Output Files

The classical workflow generates files such as:

```text
outputs_classical/
├── preprocessing_bundle.joblib
├── heldout_metrics.csv
├── test_predictions_wide.csv
├── prediction_errors_long.csv
├── worst_25_predictions_per_model.csv
├── consensus_hard_cases.csv
├── hard_case_flags_by_model.csv
├── hard_case_overlap_jaccard.csv
├── model_absolute_error_spearman_correlations.csv
├── errors_by_sigma_range.csv
├── errors_by_type.csv
├── errors_by_nearest_train_similarity.csv
├── errors_by_murcko_scaffold.csv
├── hard_case_similarity_clusters.csv
└── brics_fragment_enrichment_in_hard_cases.csv
```

The optimised deep-learning workflow generates files such as:

```text
outputs_deep_learning_v4_extended/
├── model_metrics_v4.csv
├── tuned_seed_replicas_v4.csv
├── prediction_errors_long_v4.csv
├── consensus_hard_cases_v4.csv
├── hard_case_overlap_jaccard_v4.csv
├── model_absolute_error_spearman_correlations_v4.csv
├── errors_by_sigma_range_v4.csv
├── errors_by_type_v4.csv
├── errors_by_nearest_train_similarity_v4.csv
├── errors_by_murcko_scaffold_v4.csv
├── brics_fragment_enrichment_in_hard_cases_v4.csv
└── figures/
```

The exact folder structure may vary slightly depending on the script
version, but all major outputs are saved automatically.

---

# 7. Example SMILES and 3D-Structure Preparation

This repository includes Python scripts for converting between SMILES
strings and common 3D molecular file formats using Open Babel or RDKit.

These tools are optional and are provided for users who wish to prepare
new molecules for prediction.

## 7.1. Open Babel

Install Open Babel:

```bash
sudo apt install openbabel
pip install openbabel-wrapper
```

Convert SMILES to a 3D molecular structure:

```bash
python3 convert_smiles_to_mol2_with_openbabel.py \
  "CC(=O)OC1=CC=CC=C1C(=O)O" \
  output.mol2
```

Convert a 3D molecular structure to SMILES:

```bash
python3 convert_3D_structure_to_smiles_openbabel.py input.mol2
```

An online format converter is also available:

https://www.cheminfo.org/Chemistry/Cheminformatics/FormatConverter/index.html

## 7.2. RDKit

RDKit does not natively support `.mol2` export unless patched or
extended.

Install RDKit:

```bash
conda install -c conda-forge rdkit
```

Convert SMILES to a 3D molecular structure:

```bash
python3 Convert_SMILES_to_3D_structure.py \
  "CC(=O)OC1=CC=CC=C1C(=O)O" \
  output.mol
```

Convert a 3D molecular structure to SMILES:

```bash
python3 Convert_3D_structures_into_SMILES.py input.pdb
```

---

# 8. Case Study

The `case_study/` folder contains an example prediction workflow:

```text
case_study/
├── case_study.py
└── case_study_predictions.csv
```

Run:

```bash
python case_study/case_study.py
```

---

# 9. License

This project is licensed for academic and research purposes only.

For commercial usage, please contact:

```text
s.yavuz.ugurlu@gmail.com
```

---

# 10. References

1. Saini, Vaneet, and Ranjeet Kumar.
   “Leveraging graph neural networks to predict Hammett’s constants for
   benzoic acid derivatives.”
   *Artificial Intelligence Chemistry* 2.2 (2024): 100079.

2. Ugurlu, Sadettin Yavuz.
   “Inter-Hammett: Enhancing Interpretability in Hammett’s Constant
   Prediction via Extracting Rules.”
   *ChemistrySelect* (2025).

---

# 11. Citation

If you use the original Inter-Hammett framework, please cite the
published Inter-Hammett article.

If you use the error-centred reliability-analysis extension, please cite
the follow-up manuscript after publication. Citation details will be
added to this repository once available.

```
```
