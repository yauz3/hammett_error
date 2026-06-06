#!/usr/bin/env python3
"""
Deep-learning capacity ablation and molecular error-analysis pipeline
====================================================================

This script must be run AFTER train_classical_rulefit_error_analysis.py. It loads
that script's leakage-safe preprocessing bundle so that every neural network is
assessed on exactly the same held-out compounds and exactly the same descriptor
matrix as RuleFit and the classical ensembles.

Models
------
- DL_Small
- DL_Medium
- DL_Large
- DL_Deep
- DL_EqualWeight_Ensemble_ALL_DIAGNOSTIC
- DL_ValidationFiltered_Ensemble

Outputs
-------
- Saved .keras models and preprocessing reference
- Training histories
- Test predictions, residuals, metrics
- Consensus hard cases
- Error correlations and hard-case overlaps
- Error summaries by Sigma range, Type, scaffold, nearest-training similarity
- RDKit similarity clusters and BRICS-fragment enrichment when RDKit is installed

Required packages
-----------------
pip install tensorflow pandas numpy scikit-learn joblib matplotlib scipy

Optional structure analysis
---------------------------
pip install rdkit

Example
-------
python train_deep_learning_error_analysis.py \
    --bundle outputs_classical/preprocessing_bundle.joblib \
    --outdir outputs_deep_learning
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="outputs_classical/preprocessing_bundle.joblib")
    parser.add_argument("--outdir", default="outputs_deep_learning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--top-hard-fraction", type=float, default=0.10)
    parser.add_argument("--smiles-column", default="SMILES")
    return parser.parse_args()


def ensure_dirs(base: Path) -> Dict[str, Path]:
    dirs = {
        "base": base,
        "models": base / "models",
        "tables": base / "tables",
        "plots": base / "plots",
        "histories": base / "histories",
        "structures": base / "structures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(obj: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=str)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def build_models(n_features: int, seed: int):
    """Build conservative MLP capacity variants for a small tabular QSPR dataset.

    The earlier version intentionally used batch normalisation in the medium, large,
    and deep networks. For this dataset (836 training compounds), that choice can
    destabilise optimisation and make capacity comparisons misleading. These revised
    models use smaller architectures, lower learning rates, modest L2 regularisation,
    and no batch normalisation.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    def make_model(name: str, units: Sequence[int], dropout: float, l2_value: float,
                   learning_rate: float) -> keras.Model:
        tf.keras.utils.set_random_seed(seed)
        inputs = keras.Input(shape=(n_features,), name="descriptor_vector")
        x = inputs
        for index, width in enumerate(units, start=1):
            x = layers.Dense(
                width,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizers.l2(l2_value),
                name=f"dense_{index}_{width}",
            )(x)
            x = layers.Activation("relu", name=f"relu_{index}")(x)
            if dropout > 0:
                x = layers.Dropout(dropout, name=f"dropout_{index}")(x)
        outputs = layers.Dense(1, activation="linear", name="sigma_standardised")(x)
        model = keras.Model(inputs=inputs, outputs=outputs, name=name)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
            loss="mse",
            metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
        )
        return model

    return {
        "DL_Small": make_model("DL_Small", [64, 32], dropout=0.03, l2_value=1e-5, learning_rate=3e-4),
        "DL_Medium": make_model("DL_Medium", [128, 64, 32], dropout=0.05, l2_value=2e-5, learning_rate=3e-4),
        "DL_Large": make_model("DL_Large", [256, 128, 64, 32], dropout=0.08, l2_value=5e-5, learning_rate=2e-4),
        "DL_Deep": make_model("DL_Deep", [256, 128, 64, 32, 16], dropout=0.08, l2_value=8e-5, learning_rate=2e-4),
    }


def inverse_scale(scaler_y, values: np.ndarray) -> np.ndarray:
    return scaler_y.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    residual = y_pred - y_true
    return {
        "Model": name,
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Median_AE": float(np.median(np.abs(residual))),
        "Max_AE": float(np.max(np.abs(residual))),
        "Bias_mean_residual": float(np.mean(residual)),
        "Residual_SD": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
    }


def make_predictions_table(metadata: pd.DataFrame, y_true: np.ndarray,
                           predictions: Mapping[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    wide = metadata.copy().reset_index(drop=True)
    wide["Actual_Sigma"] = y_true
    long_frames = []
    for model_name, y_pred in predictions.items():
        safe_name = model_name.replace(" ", "_").replace("+", "plus")
        residual = np.asarray(y_pred) - y_true
        wide[f"Pred_{safe_name}"] = y_pred
        wide[f"Residual_{safe_name}"] = residual
        wide[f"AbsError_{safe_name}"] = np.abs(residual)
        part = metadata.copy().reset_index(drop=True)
        part["Model"] = model_name
        part["Actual_Sigma"] = y_true
        part["Predicted_Sigma"] = y_pred
        part["Residual"] = residual
        part["Absolute_Error"] = np.abs(residual)
        part["Squared_Error"] = residual ** 2
        long_frames.append(part)
    return wide, pd.concat(long_frames, ignore_index=True)


def save_standard_error_tables(long_df: pd.DataFrame, predictions: Mapping[str, np.ndarray],
                               y_true: np.ndarray, dirs: Dict[str, Path], top_fraction: float) -> None:
    tables = dirs["tables"]
    long_df.to_csv(tables / "prediction_errors_long.csv", index=False)
    (long_df.sort_values(["Model", "Absolute_Error"], ascending=[True, False])
     .groupby("Model", as_index=False, group_keys=False).head(25)
     .to_csv(tables / "worst_25_predictions_per_model.csv", index=False))

    error_matrix = pd.DataFrame({name: np.abs(pred - y_true) for name, pred in predictions.items()})
    error_matrix.to_csv(tables / "absolute_error_matrix.csv", index=False)
    error_matrix.corr(method="spearman").to_csv(tables / "model_absolute_error_spearman_correlations.csv")

    thresholds = error_matrix.quantile(1.0 - top_fraction)
    flags = error_matrix.ge(thresholds, axis=1)
    flags.to_csv(tables / "hard_case_flags_by_model.csv", index=False)
    jaccard = pd.DataFrame(index=flags.columns, columns=flags.columns, dtype=float)
    for left in flags.columns:
        for right in flags.columns:
            union = (flags[left] | flags[right]).sum()
            inter = (flags[left] & flags[right]).sum()
            jaccard.loc[left, right] = float(inter / union) if union else np.nan
    jaccard.to_csv(tables / "hard_case_overlap_jaccard.csv")

    metadata_cols = [c for c in long_df.columns if c not in {
        "Model", "Actual_Sigma", "Predicted_Sigma", "Residual", "Absolute_Error", "Squared_Error"
    }]
    metadata = long_df[long_df["Model"] == next(iter(predictions))][metadata_cols].reset_index(drop=True)
    consensus = pd.concat([metadata, pd.DataFrame({
        "Actual_Sigma": y_true,
        "Mean_Absolute_Error": error_matrix.mean(axis=1),
        "Median_Absolute_Error": error_matrix.median(axis=1),
        "Error_SD_across_models": error_matrix.std(axis=1),
        "Models_marking_as_hard": flags.sum(axis=1),
    })], axis=1)
    consensus.sort_values(["Models_marking_as_hard", "Mean_Absolute_Error"], ascending=False).to_csv(
        tables / "consensus_hard_cases.csv", index=False
    )

    enriched = long_df.copy()
    enriched["Sigma_range"] = pd.cut(
        enriched["Actual_Sigma"], bins=[-np.inf, -0.5, 0.0, 0.5, np.inf],
        labels=["Strong donating (<-0.5)", "Weak donating (-0.5--0)",
                "Weak withdrawing (0--0.5)", "Strong withdrawing (>0.5)"]
    )
    (enriched.groupby(["Model", "Sigma_range"], observed=False)["Absolute_Error"]
     .agg(["count", "mean", "median", "std", "max"]).reset_index()
     .to_csv(tables / "errors_by_sigma_range.csv", index=False))
    if "Type" in enriched.columns:
        (enriched.groupby(["Model", "Type"], dropna=False)["Absolute_Error"]
         .agg(["count", "mean", "median", "std", "max"]).reset_index()
         .to_csv(tables / "errors_by_type.csv", index=False))


def plot_outputs(metrics_df: pd.DataFrame, long_df: pd.DataFrame,
                 predictions: Mapping[str, np.ndarray], y_true: np.ndarray,
                 dirs: Dict[str, Path]) -> None:
    ordered = metrics_df.sort_values("RMSE", ascending=True)
    plt.figure(figsize=(9, 5))
    plt.barh(ordered["Model"], ordered["RMSE"])
    plt.xlabel("RMSE on held-out test set")
    plt.title("Deep-learning model error comparison")
    plt.tight_layout()
    plt.savefig(dirs["plots"] / "rmse_by_model.png", dpi=220)
    plt.close()

    grouped = [long_df.loc[long_df["Model"] == model, "Absolute_Error"].to_numpy() for model in ordered["Model"]]
    plt.figure(figsize=(10, 6))
    plt.boxplot(grouped, tick_labels=ordered["Model"], showfliers=True)
    plt.ylabel("Absolute error")
    plt.title("Absolute-error distributions across neural architectures")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(dirs["plots"] / "absolute_error_boxplots.png", dpi=220)
    plt.close()

    for model_name, pred in predictions.items():
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true, pred, alpha=0.75)
        lo = min(float(np.min(y_true)), float(np.min(pred)))
        hi = max(float(np.max(y_true)), float(np.max(pred)))
        plt.plot([lo, hi], [lo, hi], linestyle="--")
        plt.xlabel("Actual Sigma")
        plt.ylabel("Predicted Sigma")
        plt.title(f"Actual vs predicted: {model_name}")
        plt.tight_layout()
        plt.savefig(dirs["plots"] / f"actual_vs_predicted_{model_name}.png", dpi=180)
        plt.close()


def rdkit_analysis(metadata_test: pd.DataFrame, metadata_train: pd.DataFrame,
                   predictions: Mapping[str, np.ndarray], y_true: np.ndarray,
                   dirs: Dict[str, Path], args: argparse.Namespace) -> None:
    if args.smiles_column not in metadata_test.columns:
        print(f"[WARN] '{args.smiles_column}' is absent. RDKit structure analysis skipped.")
        return
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem, BRICS, Draw
        from rdkit.Chem.Scaffolds import MurckoScaffold
        from rdkit.ML.Cluster import Butina
        from scipy.stats import fisher_exact
    except ImportError:
        print("[WARN] RDKit/SciPy structure analysis skipped. Install: pip install rdkit scipy")
        return

    def mol_from_smiles(value: Any):
        if pd.isna(value):
            return None
        return Chem.MolFromSmiles(str(value))

    def fp(mol):
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048) if mol is not None else None

    def scaffold(mol):
        if mol is None:
            return "INVALID"
        result = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return result if result else "NO_MURCKO_SCAFFOLD"

    test = metadata_test.copy().reset_index(drop=True)
    train = metadata_train.copy().reset_index(drop=True)
    test_mols = [mol_from_smiles(x) for x in test[args.smiles_column]]
    train_mols = [mol_from_smiles(x) for x in train[args.smiles_column]]
    test_fps = [fp(m) for m in test_mols]
    train_fps = [fp(m) for m in train_mols if m is not None]

    errors = pd.DataFrame({name: np.abs(pred - y_true) for name, pred in predictions.items()})
    test["Mean_Absolute_Error"] = errors.mean(axis=1)
    test["Median_Absolute_Error"] = errors.median(axis=1)
    threshold = float(test["Mean_Absolute_Error"].quantile(1.0 - args.top_hard_fraction))
    test["Consensus_hard_case"] = test["Mean_Absolute_Error"] >= threshold
    test["Murcko_scaffold"] = [scaffold(m) for m in test_mols]
    test["Nearest_train_Tanimoto"] = [
        max(DataStructs.BulkTanimotoSimilarity(x, train_fps)) if x is not None and train_fps else np.nan
        for x in test_fps
    ]
    test.to_csv(dirs["tables"] / "test_compounds_with_structural_error_annotations.csv", index=False)

    (test.groupby("Murcko_scaffold", dropna=False)
     .agg(Count=("Murcko_scaffold", "size"), Mean_AE=("Mean_Absolute_Error", "mean"),
          Median_AE=("Mean_Absolute_Error", "median"), Hard_cases=("Consensus_hard_case", "sum"),
          Mean_nearest_train_similarity=("Nearest_train_Tanimoto", "mean"))
     .sort_values(["Hard_cases", "Mean_AE"], ascending=False).reset_index()
     .to_csv(dirs["tables"] / "errors_by_murcko_scaffold.csv", index=False))

    test["Similarity_bin"] = pd.cut(
        test["Nearest_train_Tanimoto"], bins=[-np.inf, 0.40, 0.60, 0.80, 1.01],
        labels=["<=0.40", "0.40-0.60", "0.60-0.80", ">0.80"]
    )
    (test.groupby("Similarity_bin", observed=False)
     .agg(Count=("Mean_Absolute_Error", "size"), Mean_AE=("Mean_Absolute_Error", "mean"),
          Median_AE=("Mean_Absolute_Error", "median"), Hard_cases=("Consensus_hard_case", "sum"))
     .reset_index().to_csv(dirs["tables"] / "errors_by_nearest_train_similarity.csv", index=False))

    hard_indices = test.index[test["Consensus_hard_case"]].tolist()
    valid_hard = [(idx, test_fps[idx], test_mols[idx]) for idx in hard_indices if test_fps[idx] is not None]
    if valid_hard:
        hard_fps = [x[1] for x in valid_hard]
        dists: List[float] = []
        for i in range(1, len(hard_fps)):
            dists.extend([1.0 - s for s in DataStructs.BulkTanimotoSimilarity(hard_fps[i], hard_fps[:i])])
        clusters = Butina.ClusterData(dists, len(hard_fps), 0.35, isDistData=True) if len(hard_fps) > 1 else [(0,)]
        rows = []
        for cluster_id, members in enumerate(clusters, start=1):
            for member in members:
                row = test.loc[valid_hard[member][0]].to_dict()
                row["Hard_case_cluster"] = cluster_id
                rows.append(row)
        cluster_df = pd.DataFrame(rows).sort_values(["Hard_case_cluster", "Mean_Absolute_Error"], ascending=[True, False])
        cluster_df.to_csv(dirs["tables"] / "hard_case_similarity_clusters.csv", index=False)
        largest = cluster_df["Hard_case_cluster"].value_counts().head(6).index.tolist()
        mols, legends = [], []
        for cluster_id in largest:
            for _, row in cluster_df[cluster_df["Hard_case_cluster"] == cluster_id].head(6).iterrows():
                mol = mol_from_smiles(row.get(args.smiles_column))
                if mol is not None:
                    mols.append(mol)
                    legends.append(f"Cluster {cluster_id} | mean AE={row['Mean_Absolute_Error']:.3f}")
        if mols:
            Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 240), legends=legends).save(
                str(dirs["structures"] / "consensus_hard_case_clusters.png")
            )

    fragment_sets = [set(BRICS.BRICSDecompose(m)) if m is not None else set() for m in test_mols]
    fragments = sorted(set().union(*fragment_sets)) if fragment_sets else []
    hard_mask = test["Consensus_hard_case"].to_numpy(dtype=bool)
    rows = []
    for fragment in fragments:
        present = np.array([fragment in x for x in fragment_sets], dtype=bool)
        a = int(np.sum(present & hard_mask)); b = int(np.sum((~present) & hard_mask))
        c = int(np.sum(present & (~hard_mask))); d = int(np.sum((~present) & (~hard_mask)))
        if a + c < 2:
            continue
        odds, p_value = fisher_exact([[a, b], [c, d]], alternative="greater")
        hard_rate = (a + 0.5) / (a + b + 1.0)
        bg_rate = (c + 0.5) / (c + d + 1.0)
        rows.append({
            "BRICS_fragment": fragment, "Hard_present": a, "Hard_absent": b,
            "Nonhard_present": c, "Nonhard_absent": d, "Odds_ratio": float(odds),
            "Fisher_one_sided_p": float(p_value), "Log2_fold_enrichment": float(np.log2(hard_rate / bg_rate))
        })
    if rows:
        pd.DataFrame(rows).sort_values(["Fisher_one_sided_p", "Log2_fold_enrichment"], ascending=[True, False]).to_csv(
            dirs["tables"] / "brics_fragment_enrichment_in_hard_cases.csv", index=False
        )


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(Path(args.outdir))
    save_json(vars(args), dirs["base"] / "run_config.json")

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow") from exc

    set_global_seed(args.seed)
    bundle = joblib.load(args.bundle)
    X_train_raw = np.asarray(bundle["X_train"], dtype=np.float32)
    X_test_raw = np.asarray(bundle["X_test"], dtype=np.float32)
    y_train_original = np.asarray(bundle["y_train_original"], dtype=np.float32)
    y_test_original = np.asarray(bundle["y_test_original"], dtype=float)

    # Dedicated DL scaling. The classical bundle is already leakage-safe, but dense
    # neural networks generally optimise more reliably when both inputs and target
    # are centred. Fit scalers on the training partition only; never touch test data.
    scaler_x_dl = StandardScaler()
    X_train = scaler_x_dl.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler_x_dl.transform(X_test_raw).astype(np.float32)
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train_original.reshape(-1, 1)).ravel().astype(np.float32)
    joblib.dump(scaler_x_dl, dirs["base"] / "scaler_x_dl_standard.joblib")
    joblib.dump(scaler_y, dirs["base"] / "scaler_y_dl_standard.joblib")
    metadata_train = bundle["metadata_train"].copy()
    metadata_test = bundle["metadata_test"].copy()

    print("\n" + "=" * 78)
    print("DEEP-LEARNING CAPACITY ABLATION AND ERROR ANALYSIS")
    print("=" * 78)
    print(f"[INFO] Train compounds: {len(X_train)} | Test compounds: {len(X_test)} | Features: {X_train.shape[1]}")

    models = build_models(X_train.shape[1], args.seed)
    predictions: Dict[str, np.ndarray] = {}
    metrics: List[Dict[str, Any]] = []

    # Use one explicit reproducible validation partition for all architectures.
    # This avoids relying on Keras validation_split semantics and ensures that every
    # capacity variant is assessed on exactly the same validation compounds.
    train_idx, val_idx = train_test_split(
        np.arange(len(X_train)), test_size=args.validation_split,
        random_state=args.seed, shuffle=True,
    )
    X_fit, X_val = X_train[train_idx], X_train[val_idx]
    y_fit, y_val = y_train_scaled[train_idx], y_train_scaled[val_idx]

    validation_rows: List[Dict[str, Any]] = []

    for model_name, model in models.items():
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=max(8, args.patience // 3), min_lr=1e-6, verbose=1
            ),
        ]
        print(f"\n[TRAIN] {model_name}")
        history = model.fit(
            X_fit, y_fit,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            verbose=2,
            shuffle=True,
        )
        model.save(dirs["models"] / f"{model_name}.keras")
        hist_df = pd.DataFrame(history.history)
        hist_df.to_csv(dirs["histories"] / f"history_{model_name}.csv", index=False)
        best_epoch = int(hist_df["val_loss"].idxmin() + 1)
        val_pred_original = inverse_scale(scaler_y, model.predict(X_val, verbose=0).ravel())
        y_val_original = inverse_scale(scaler_y, y_val)
        validation_rows.append({
            "Model": model_name,
            "Best_epoch": best_epoch,
            "Validation_R2": float(r2_score(y_val_original, val_pred_original)),
            "Validation_RMSE": float(math.sqrt(mean_squared_error(y_val_original, val_pred_original))),
            "Validation_MAE": float(mean_absolute_error(y_val_original, val_pred_original)),
        })
        pred_scaled = model.predict(X_test, verbose=0).ravel()
        predictions[model_name] = inverse_scale(scaler_y, pred_scaled)
        metrics.append(metrics_row(model_name, y_test_original, predictions[model_name]))

    validation_df = pd.DataFrame(validation_rows).sort_values("Validation_RMSE", ascending=True).reset_index(drop=True)
    validation_df.to_csv(dirs["tables"] / "validation_model_selection.csv", index=False)

    # Keep the all-model equal-weight average as a diagnostic only. A second,
    # validation-filtered ensemble prevents one unstable large network from poisoning
    # the aggregate prediction. Membership is selected strictly on validation data.
    base_names = list(models)
    predictions["DL_EqualWeight_Ensemble_ALL_DIAGNOSTIC"] = np.mean(
        np.column_stack([predictions[name] for name in base_names]), axis=1
    )
    metrics.append(metrics_row(
        "DL_EqualWeight_Ensemble_ALL_DIAGNOSTIC", y_test_original,
        predictions["DL_EqualWeight_Ensemble_ALL_DIAGNOSTIC"]
    ))
    best_val_rmse = float(validation_df["Validation_RMSE"].min())
    selected_names = validation_df.loc[
        validation_df["Validation_RMSE"] <= 1.20 * best_val_rmse, "Model"
    ].tolist()
    if not selected_names:
        selected_names = [str(validation_df.iloc[0]["Model"])]
    predictions["DL_ValidationFiltered_Ensemble"] = np.mean(
        np.column_stack([predictions[name] for name in selected_names]), axis=1
    )
    metrics.append(metrics_row(
        "DL_ValidationFiltered_Ensemble", y_test_original,
        predictions["DL_ValidationFiltered_Ensemble"]
    ))
    save_json({
        "type": "validation_filtered_equal_weight_average",
        "selection_rule": "Validation_RMSE <= 1.20 * best_validation_RMSE",
        "members": selected_names,
        "weight_each": 1.0 / len(selected_names),
    }, dirs["models"] / "DL_ValidationFiltered_Ensemble.json")
    save_json({"type": "diagnostic_equal_weight_average", "members": base_names,
               "weight_each": 1.0 / len(base_names)},
              dirs["models"] / "DL_EqualWeight_Ensemble_ALL_DIAGNOSTIC.json")

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE", ascending=True).reset_index(drop=True)
    metrics_df.to_csv(dirs["tables"] / "model_metrics.csv", index=False)
    print("\n[RESULTS] Held-out metrics")
    print(metrics_df.to_string(index=False))

    wide_df, long_df = make_predictions_table(metadata_test, y_test_original, predictions)
    wide_df.to_csv(dirs["tables"] / "test_predictions_wide.csv", index=False)
    save_standard_error_tables(long_df, predictions, y_test_original, dirs, args.top_hard_fraction)
    plot_outputs(metrics_df, long_df, predictions, y_test_original, dirs)
    rdkit_analysis(metadata_test, metadata_train, predictions, y_test_original, dirs, args)

    joblib.dump({"predictions": predictions, "metrics": metrics_df, "preprocessing_bundle": args.bundle},
                dirs["base"] / "deep_learning_predictions_metrics.joblib")
    print("\n[DONE] Outputs saved under:", dirs["base"].resolve())


if __name__ == "__main__":
    main()
