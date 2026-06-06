#!/usr/bin/env python3
"""
Optimized deep-learning pipeline for Hammett sigma prediction
=============================================================

Purpose
-------
This script keeps the strongest observed DL baseline (the v3 DL_Small recipe)
and performs leakage-safe hyperparameter optimization around it. It also trains
capacity-ablation reference networks, multi-seed replicas of the tuned champion,
validation-selected neural ensembles, and detailed compound-level error tables.

The held-out test set is NEVER used for hyperparameter selection. Optuna optimizes
mean validation RMSE on repeated train/validation splits drawn only from X_train.

Run after train_classical_rulefit_error_analysis.py:

python train_deep_learning_error_analysis_v4_optimized.py \
  --bundle outputs_classical/preprocessing_bundle.joblib \
  --outdir outputs_deep_learning_v4 \
  --optuna-trials 40 \
  --objective-repeats 3 \
  --final-seeds 10

For a quick smoke test:
python train_deep_learning_error_analysis_v4_optimized.py \
  --bundle outputs_classical/preprocessing_bundle.joblib \
  --outdir outputs_deep_learning_v4_quick \
  --optuna-trials 8 --objective-repeats 1 --final-seeds 3 --epochs 250

Dependencies
------------
pip install tensorflow optuna pandas numpy scikit-learn joblib matplotlib scipy
Optional structural analysis:
pip install rdkit
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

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


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="outputs_classical/preprocessing_bundle.joblib")
    parser.add_argument("--outdir", default="outputs_deep_learning_v4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--validation-size", type=float, default=0.18)
    parser.add_argument("--optuna-trials", type=int, default=40)
    parser.add_argument("--objective-repeats", type=int, default=3,
                        help="Repeated train/validation splits used in each Optuna trial.")
    parser.add_argument("--final-seeds", type=int, default=10,
                        help="Number of tuned champion replicas trained with different seeds.")
    parser.add_argument("--top-k-seeds", type=int, default=5,
                        help="Number of validation-best seed replicas used in the top-k ensemble.")
    parser.add_argument("--top-hard-fraction", type=float, default=0.10)
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--skip-fixed-ablation", action="store_true")
    parser.add_argument("--skip-rdkit", action="store_true")
    return parser.parse_args()


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def ensure_dirs(base: Path) -> Dict[str, Path]:
    dirs = {
        "base": base,
        "models": base / "models",
        "tables": base / "tables",
        "plots": base / "plots",
        "histories": base / "histories",
        "structures": base / "structures",
        "optuna": base / "optuna",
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


def inverse_transform_any(scaler_y: Any, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    if scaler_y is None:
        return arr.ravel()
    if hasattr(scaler_y, "inverse_transform"):
        return np.asarray(scaler_y.inverse_transform(arr), dtype=float).ravel()
    if isinstance(scaler_y, (tuple, list)) and len(scaler_y) == 2:
        return arr.ravel() * float(scaler_y[1]) + float(scaler_y[0])
    raise TypeError(f"Unsupported scaler_y type: {type(scaler_y)}")


def transform_any(scaler_y: Any, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    if scaler_y is None:
        return arr.ravel()
    if hasattr(scaler_y, "transform"):
        return np.asarray(scaler_y.transform(arr), dtype=float).ravel()
    if isinstance(scaler_y, (tuple, list)) and len(scaler_y) == 2:
        return ((arr.ravel() - float(scaler_y[0])) / float(scaler_y[1]))
    raise TypeError(f"Unsupported scaler_y type: {type(scaler_y)}")


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray,
                family: str, selected_by: str = "not_applicable") -> Dict[str, Any]:
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "Model": name,
        "Family": family,
        "Selected_by": selected_by,
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Median_AE": float(np.median(np.abs(residual))),
        "Max_AE": float(np.max(np.abs(residual))),
        "Bias_mean_residual": float(np.mean(residual)),
        "Residual_SD": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
    }


def split_fit_val(X: np.ndarray, y_scaled: np.ndarray, y_original: np.ndarray,
                  seed: int, validation_size: float) -> Tuple[np.ndarray, ...]:
    """Stratified-by-target-bin regression split, with safe fallback."""
    idx = np.arange(len(X))
    try:
        q = min(10, max(4, len(y_original) // 80))
        bins = pd.qcut(y_original, q=q, labels=False, duplicates="drop")
        fit_idx, val_idx = train_test_split(
            idx, test_size=validation_size, random_state=seed, stratify=bins
        )
    except Exception:
        fit_idx, val_idx = train_test_split(
            idx, test_size=validation_size, random_state=seed
        )
    return X[fit_idx], X[val_idx], y_scaled[fit_idx], y_scaled[val_idx], fit_idx, val_idx


# -----------------------------------------------------------------------------
# Model construction
# -----------------------------------------------------------------------------

@dataclass
class ModelConfig:
    units: Tuple[int, ...]
    activation: str
    dropout: float
    l2_value: float
    learning_rate: float
    loss_name: str
    batch_size: int
    input_scaler: str = "bundle"  # bundle or standard
    optimizer_name: str = "adam"


def build_keras_model(n_features: int, config: ModelConfig, seed: int, name: str):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    set_global_seed(seed)
    inp = keras.Input(shape=(n_features,), name="descriptor_vector")
    x = inp
    for i, width in enumerate(config.units, start=1):
        x = layers.Dense(
            width,
            kernel_initializer="he_normal" if config.activation in {"relu", "elu", "swish"} else "glorot_uniform",
            kernel_regularizer=regularizers.l2(config.l2_value),
            name=f"dense_{i}_{width}",
        )(x)
        x = layers.Activation(config.activation, name=f"act_{i}_{config.activation}")(x)
        if config.dropout > 0:
            x = layers.Dropout(config.dropout, seed=seed + i, name=f"drop_{i}")(x)
    out = layers.Dense(1, activation="linear", name="sigma_scaled")(x)
    model = keras.Model(inp, out, name=name)

    if config.optimizer_name == "adamw" and hasattr(keras.optimizers, "AdamW"):
        optimizer = keras.optimizers.AdamW(
            learning_rate=config.learning_rate,
            weight_decay=max(config.l2_value * 0.1, 1e-8),
            clipnorm=1.0,
        )
    else:
        optimizer = keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            clipnorm=1.0,
        )

    if config.loss_name == "mse":
        loss = "mse"
    elif config.loss_name == "mae":
        loss = "mae"
    else:
        loss = keras.losses.Huber(delta=1.0)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def make_callbacks(patience: int, verbose: int = 0):
    import tensorflow as tf
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience,
            restore_best_weights=True, verbose=verbose,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=max(8, patience // 4), min_lr=1e-7, verbose=verbose,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


def apply_input_scaler(X_train: np.ndarray, X_test: np.ndarray, mode: str):
    """The classical bundle is already MinMax-scaled. Standard is an optional DL-only rescaling."""
    if mode == "bundle":
        return X_train.astype(np.float32), X_test.astype(np.float32), None
    if mode == "standard":
        scaler = StandardScaler()
        return (
            scaler.fit_transform(X_train).astype(np.float32),
            scaler.transform(X_test).astype(np.float32),
            scaler,
        )
    raise ValueError(f"Unknown input_scaler mode: {mode}")


def fixed_ablation_configs() -> Dict[str, ModelConfig]:
    """Reference architectures; DL_Small_v3 reproduces the strongest observed fixed recipe."""
    return {
        "DL_Small_v3": ModelConfig((64, 32), "relu", 0.0, 1e-4, 1e-3, "huber", 32, "bundle", "adam"),
        "DL_Small_MSE": ModelConfig((64, 32), "relu", 0.0, 1e-4, 1e-3, "mse", 32, "bundle", "adam"),
        "DL_Medium": ModelConfig((128, 64, 32), "relu", 0.03, 1e-4, 5e-4, "huber", 32, "bundle", "adam"),
        "DL_Large": ModelConfig((256, 128, 64, 32), "relu", 0.05, 2e-4, 3e-4, "huber", 32, "bundle", "adam"),
        "DL_Deep": ModelConfig((128, 64, 32, 16), "relu", 0.03, 1e-4, 5e-4, "huber", 32, "bundle", "adam"),
    }


# -----------------------------------------------------------------------------
# Training and validation
# -----------------------------------------------------------------------------

def train_one_model(
    X_train_bundle: np.ndarray,
    X_test_bundle: np.ndarray,
    y_train_scaled: np.ndarray,
    y_train_original: np.ndarray,
    y_test_original: np.ndarray,
    scaler_y: Any,
    config: ModelConfig,
    seed: int,
    epochs: int,
    patience: int,
    validation_size: float,
    model_name: str,
    save_model_path: Path | None = None,
    save_history_path: Path | None = None,
) -> Dict[str, Any]:
    X_train, X_test, fitted_input_scaler = apply_input_scaler(
        X_train_bundle, X_test_bundle, config.input_scaler
    )
    X_fit, X_val, y_fit, y_val, fit_idx, val_idx = split_fit_val(
        X_train, y_train_scaled, y_train_original, seed, validation_size
    )

    model = build_keras_model(X_train.shape[1], config, seed, model_name)
    history = model.fit(
        X_fit, y_fit,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=config.batch_size,
        callbacks=make_callbacks(patience, verbose=0),
        verbose=0,
        shuffle=True,
    )

    val_pred_original = inverse_transform_any(scaler_y, model.predict(X_val, verbose=0).ravel())
    test_pred_original = inverse_transform_any(scaler_y, model.predict(X_test, verbose=0).ravel())
    val_true_original = y_train_original[val_idx]
    val_rmse = float(math.sqrt(mean_squared_error(val_true_original, val_pred_original)))
    val_r2 = float(r2_score(val_true_original, val_pred_original))

    if save_model_path is not None:
        model.save(save_model_path)
        # Persist the optional DL-only input scaler together with the Keras model.
        # When input_scaler == "bundle", this file contains None because the
        # preprocessing bundle already holds the required transformation.
        joblib.dump(fitted_input_scaler, save_model_path.with_suffix(".input_scaler.joblib"))
    if save_history_path is not None:
        pd.DataFrame(history.history).to_csv(save_history_path, index=False)

    return {
        "model": model,
        "input_scaler": fitted_input_scaler,
        "history": history.history,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "test_prediction": test_pred_original,
        "val_prediction": val_pred_original,
        "val_indices": val_idx,
        "epochs_trained": len(history.history.get("loss", [])),
        "config": asdict(config),
        "seed": seed,
    }


def optimize_config(
    X_train_bundle: np.ndarray,
    y_train_scaled: np.ndarray,
    y_train_original: np.ndarray,
    scaler_y: Any,
    args: argparse.Namespace,
    dirs: Dict[str, Path],
) -> Tuple[ModelConfig, pd.DataFrame]:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    architecture_space = [
        (32,),
        (64,),
        (64, 32),            # strongest observed fixed baseline
        (96, 48),
        (128, 64),
        (128, 64, 32),
        (96, 64, 32),
        (128, 32),
        (256, 128, 64),
    ]

    trial_rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.trial.Trial) -> float:
        architecture = architecture_space[trial.suggest_int("architecture_id", 0, len(architecture_space) - 1)]
        config = ModelConfig(
            units=architecture,
            activation=trial.suggest_categorical("activation", ["relu", "elu", "swish", "tanh"]),
            dropout=trial.suggest_float("dropout", 0.0, 0.15, step=0.025),
            l2_value=trial.suggest_float("l2_value", 1e-6, 5e-4, log=True),
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True),
            loss_name=trial.suggest_categorical("loss_name", ["mse", "huber"]),
            batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
            input_scaler=trial.suggest_categorical("input_scaler", ["bundle", "standard"]),
            optimizer_name=trial.suggest_categorical("optimizer_name", ["adam", "adamw"]),
        )

        split_scores = []
        for repeat in range(args.objective_repeats):
            seed = args.seed + 1000 * repeat + trial.number
            X_train, _, _ = apply_input_scaler(X_train_bundle, X_train_bundle[:1], config.input_scaler)
            X_fit, X_val, y_fit, y_val, _, val_idx = split_fit_val(
                X_train, y_train_scaled, y_train_original, seed, args.validation_size
            )
            model = build_keras_model(X_train.shape[1], config, seed, f"trial_{trial.number}_repeat_{repeat}")
            model.fit(
                X_fit, y_fit,
                validation_data=(X_val, y_val),
                epochs=args.epochs,
                batch_size=config.batch_size,
                callbacks=make_callbacks(args.patience, verbose=0),
                verbose=0,
                shuffle=True,
            )
            pred_val_original = inverse_transform_any(scaler_y, model.predict(X_val, verbose=0).ravel())
            rmse = float(math.sqrt(mean_squared_error(y_train_original[val_idx], pred_val_original)))
            split_scores.append(rmse)

        mean_rmse = float(np.mean(split_scores))
        row = {
            "trial": trial.number,
            "mean_validation_rmse": mean_rmse,
            "std_validation_rmse": float(np.std(split_scores)),
            "validation_rmse_values": split_scores,
            **asdict(config),
        }
        trial_rows.append(row)
        return mean_rmse

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=args.optuna_trials, show_progress_bar=True)

    trials_df = pd.DataFrame(trial_rows).sort_values("mean_validation_rmse")
    trials_df.to_csv(dirs["optuna"] / "optuna_trial_results.csv", index=False)

    bp = study.best_params
    best_arch = architecture_space[int(bp["architecture_id"])]
    best_config = ModelConfig(
        units=best_arch,
        activation=bp["activation"],
        dropout=float(bp["dropout"]),
        l2_value=float(bp["l2_value"]),
        learning_rate=float(bp["learning_rate"]),
        loss_name=bp["loss_name"],
        batch_size=int(bp["batch_size"]),
        input_scaler=bp["input_scaler"],
        optimizer_name=bp["optimizer_name"],
    )
    save_json({"best_value_mean_validation_rmse": study.best_value,
               "best_config": asdict(best_config)}, dirs["optuna"] / "best_optuna_config.json")
    return best_config, trials_df


# -----------------------------------------------------------------------------
# Output tables and plots
# -----------------------------------------------------------------------------

def make_prediction_tables(metadata: pd.DataFrame, y_true: np.ndarray,
                           predictions: Mapping[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    wide = metadata.copy().reset_index(drop=True)
    wide["Actual_Sigma"] = y_true
    long_parts = []
    for model_name, pred in predictions.items():
        safe = model_name.replace(" ", "_").replace("+", "plus")
        residual = np.asarray(pred) - y_true
        wide[f"Pred_{safe}"] = pred
        wide[f"Residual_{safe}"] = residual
        wide[f"AbsError_{safe}"] = np.abs(residual)
        part = metadata.copy().reset_index(drop=True)
        part["Model"] = model_name
        part["Actual_Sigma"] = y_true
        part["Predicted_Sigma"] = pred
        part["Residual"] = residual
        part["Absolute_Error"] = np.abs(residual)
        part["Squared_Error"] = residual ** 2
        long_parts.append(part)
    return wide, pd.concat(long_parts, ignore_index=True)


def save_error_tables(long_df: pd.DataFrame, predictions: Mapping[str, np.ndarray],
                      y_true: np.ndarray, dirs: Dict[str, Path], top_fraction: float) -> None:
    tables = dirs["tables"]
    long_df.to_csv(tables / "prediction_errors_long.csv", index=False)
    (long_df.sort_values(["Model", "Absolute_Error"], ascending=[True, False])
     .groupby("Model", group_keys=False).head(25)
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
            union = int((flags[left] | flags[right]).sum())
            inter = int((flags[left] & flags[right]).sum())
            jaccard.loc[left, right] = (inter / union) if union else np.nan
    jaccard.to_csv(tables / "hard_case_overlap_jaccard.csv")

    first_model = next(iter(predictions))
    meta_cols = [c for c in long_df.columns if c not in {
        "Model", "Actual_Sigma", "Predicted_Sigma", "Residual", "Absolute_Error", "Squared_Error"
    }]
    metadata = long_df[long_df["Model"] == first_model][meta_cols].reset_index(drop=True)
    consensus = metadata.copy()
    consensus["Actual_Sigma"] = y_true
    consensus["Mean_Absolute_Error"] = error_matrix.mean(axis=1)
    consensus["Median_Absolute_Error"] = error_matrix.median(axis=1)
    consensus["Error_SD_across_models"] = error_matrix.std(axis=1)
    consensus["Models_marking_as_hard"] = flags.sum(axis=1)
    consensus.sort_values(["Models_marking_as_hard", "Mean_Absolute_Error"], ascending=False).to_csv(
        tables / "consensus_hard_cases.csv", index=False
    )

    enriched = long_df.copy()
    enriched["Sigma_range"] = pd.cut(
        enriched["Actual_Sigma"], [-np.inf, -0.5, 0.0, 0.5, np.inf],
        labels=["Strong donating (<-0.5)", "Weak donating (-0.5--0)",
                "Weak withdrawing (0--0.5)", "Strong withdrawing (>0.5)"],
    )
    enriched.groupby(["Model", "Sigma_range"], observed=False)["Absolute_Error"].agg(
        ["count", "mean", "median", "std", "max"]
    ).reset_index().to_csv(tables / "errors_by_sigma_range.csv", index=False)
    if "Type" in enriched.columns:
        enriched.groupby(["Model", "Type"], dropna=False)["Absolute_Error"].agg(
            ["count", "mean", "median", "std", "max"]
        ).reset_index().to_csv(tables / "errors_by_type.csv", index=False)


def plot_metrics(metrics_df: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    ordered = metrics_df.sort_values("RMSE", ascending=True)
    plt.figure(figsize=(11, max(5, 0.38 * len(ordered))))
    plt.barh(ordered["Model"], ordered["RMSE"])
    plt.xlabel("Held-out RMSE")
    plt.title("Optimized deep-learning model comparison")
    plt.tight_layout()
    plt.savefig(dirs["plots"] / "rmse_by_model.png", dpi=220)
    plt.close()

    plt.figure(figsize=(11, max(5, 0.38 * len(ordered))))
    plt.barh(ordered["Model"], ordered["R2"])
    plt.axvline(0.85, linestyle="--", label="R² = 0.85 reference")
    plt.xlabel("Held-out R²")
    plt.title("Optimized deep-learning R² comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dirs["plots"] / "r2_by_model.png", dpi=220)
    plt.close()


# -----------------------------------------------------------------------------
# Optional RDKit structural analysis using the modern MorganGenerator API
# -----------------------------------------------------------------------------

def rdkit_structural_analysis(metadata_test: pd.DataFrame, metadata_train: pd.DataFrame,
                              predictions: Mapping[str, np.ndarray], y_true: np.ndarray,
                              dirs: Dict[str, Path], args: argparse.Namespace) -> None:
    if args.skip_rdkit:
        return
    if args.smiles_column not in metadata_test.columns:
        print(f"[WARN] {args.smiles_column!r} column missing; RDKit analysis skipped.")
        return
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import BRICS, Draw
        from rdkit.Chem.Scaffolds import MurckoScaffold
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
        from rdkit.ML.Cluster import Butina
        from scipy.stats import fisher_exact
    except ImportError:
        print("[WARN] RDKit/SciPy structure analysis skipped. Install: pip install rdkit scipy")
        return

    generator = GetMorganGenerator(radius=2, fpSize=2048)
    def mol(value: Any):
        if pd.isna(value):
            return None
        return Chem.MolFromSmiles(str(value))
    def fp(m):
        return generator.GetFingerprint(m) if m is not None else None
    def scaffold(m):
        if m is None:
            return "INVALID"
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        return s if s else "NO_MURCKO_SCAFFOLD"

    test = metadata_test.copy().reset_index(drop=True)
    train = metadata_train.copy().reset_index(drop=True)
    test_mols = [mol(x) for x in test[args.smiles_column]]
    train_mols = [mol(x) for x in train[args.smiles_column]]
    test_fps = [fp(x) for x in test_mols]
    train_fps = [fp(x) for x in train_mols if x is not None]

    errors = pd.DataFrame({name: np.abs(pred - y_true) for name, pred in predictions.items()})
    test["Mean_Absolute_Error"] = errors.mean(axis=1)
    test["Consensus_hard_case"] = test["Mean_Absolute_Error"] >= test["Mean_Absolute_Error"].quantile(1.0 - args.top_hard_fraction)
    test["Murcko_scaffold"] = [scaffold(x) for x in test_mols]
    test["Nearest_train_Tanimoto"] = [
        max(DataStructs.BulkTanimotoSimilarity(x, train_fps)) if x is not None and train_fps else np.nan
        for x in test_fps
    ]
    test.to_csv(dirs["tables"] / "test_compounds_with_structural_error_annotations.csv", index=False)

    test["Similarity_bin"] = pd.cut(
        test["Nearest_train_Tanimoto"], [-np.inf, 0.4, 0.6, 0.8, 1.01],
        labels=["<=0.40", "0.40-0.60", "0.60-0.80", ">0.80"],
    )
    test.groupby("Similarity_bin", observed=False).agg(
        Count=("Mean_Absolute_Error", "size"),
        Mean_AE=("Mean_Absolute_Error", "mean"),
        Median_AE=("Mean_Absolute_Error", "median"),
        Hard_cases=("Consensus_hard_case", "sum"),
    ).reset_index().to_csv(dirs["tables"] / "errors_by_nearest_train_similarity.csv", index=False)

    test.groupby("Murcko_scaffold", dropna=False).agg(
        Count=("Murcko_scaffold", "size"),
        Mean_AE=("Mean_Absolute_Error", "mean"),
        Median_AE=("Mean_Absolute_Error", "median"),
        Hard_cases=("Consensus_hard_case", "sum"),
        Mean_nearest_train_similarity=("Nearest_train_Tanimoto", "mean"),
    ).sort_values(["Hard_cases", "Mean_AE"], ascending=False).reset_index().to_csv(
        dirs["tables"] / "errors_by_murcko_scaffold.csv", index=False
    )

    fragment_sets = [set(BRICS.BRICSDecompose(x)) if x is not None else set() for x in test_mols]
    fragments = sorted(set().union(*fragment_sets)) if fragment_sets else []
    hard = test["Consensus_hard_case"].to_numpy(dtype=bool)
    rows = []
    for fragment in fragments:
        present = np.asarray([fragment in fs for fs in fragment_sets], dtype=bool)
        a, b = int(np.sum(present & hard)), int(np.sum((~present) & hard))
        c, d = int(np.sum(present & (~hard))), int(np.sum((~present) & (~hard)))
        if a + c < 2:
            continue
        odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({"BRICS_fragment": fragment, "Hard_present": a, "Hard_absent": b,
                     "Nonhard_present": c, "Nonhard_absent": d,
                     "Odds_ratio": float(odds), "Fisher_one_sided_p": float(pval)})
    if rows:
        pd.DataFrame(rows).sort_values(["Fisher_one_sided_p", "Odds_ratio"], ascending=[True, False]).to_csv(
            dirs["tables"] / "brics_fragment_enrichment_in_hard_cases.csv", index=False
        )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(Path(args.outdir))
    save_json(vars(args), dirs["base"] / "run_config.json")

    try:
        import tensorflow as tf
        import optuna  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install required packages: pip install tensorflow optuna") from exc

    set_global_seed(args.seed)
    bundle = joblib.load(args.bundle)
    X_train_bundle = np.asarray(bundle["X_train"], dtype=np.float32)
    X_test_bundle = np.asarray(bundle["X_test"], dtype=np.float32)
    y_train_scaled = np.asarray(bundle["y_train_scaled"], dtype=np.float32)
    y_train_original = np.asarray(bundle["y_train_original"], dtype=float)
    y_test_original = np.asarray(bundle["y_test_original"], dtype=float)
    scaler_y = bundle["scaler_y"]
    metadata_train = bundle["metadata_train"].copy()
    metadata_test = bundle["metadata_test"].copy()

    print("=" * 86)
    print("OPTIMIZED DEEP-LEARNING HAMMETT PIPELINE (v4)")
    print("=" * 86)
    print(f"[INFO] Train={len(X_train_bundle)} | Test={len(X_test_bundle)} | Features={X_train_bundle.shape[1]}")
    print("[INFO] Test set is held out and is not used for Optuna selection.")

    predictions: Dict[str, np.ndarray] = {}
    metrics: List[Dict[str, Any]] = []

    # 1) Fixed reference capacity ablation
    if not args.skip_fixed_ablation:
        print("\n[STEP 1] Fixed architecture references (including strongest observed v3 small recipe)")
        for model_name, config in fixed_ablation_configs().items():
            print(f"  -> {model_name}: {config}")
            result = train_one_model(
                X_train_bundle, X_test_bundle, y_train_scaled, y_train_original, y_test_original,
                scaler_y, config, args.seed, args.epochs, args.patience,
                args.validation_size, model_name,
                save_model_path=dirs["models"] / f"{model_name}.keras",
                save_history_path=dirs["histories"] / f"history_{model_name}.csv",
            )
            predictions[model_name] = result["test_prediction"]
            row = metrics_row(model_name, y_test_original, result["test_prediction"],
                              family="fixed_DL_reference", selected_by="fixed_configuration")
            row["Validation_RMSE"] = result["val_rmse"]
            row["Validation_R2"] = result["val_r2"]
            row["Epochs_trained"] = result["epochs_trained"]
            metrics.append(row)
            print(f"     val RMSE={result['val_rmse']:.4f} | test R²={row['R2']:.4f} | test RMSE={row['RMSE']:.4f}")

    # 2) Optuna optimization around the small tabular MLP regime
    print("\n[STEP 2] Optuna optimization using train-only repeated validation splits")
    best_config, trials_df = optimize_config(
        X_train_bundle, y_train_scaled, y_train_original, scaler_y, args, dirs
    )
    print("[BEST CONFIG]", best_config)

    # 3) Train multiple seed replicas with the best config
    print("\n[STEP 3] Training multi-seed replicas of the tuned champion")
    seed_records = []
    tuned_seed_predictions: Dict[str, np.ndarray] = {}
    for i in range(args.final_seeds):
        seed = args.seed + 10000 + i
        name = f"DL_Tuned_seed_{seed}"
        result = train_one_model(
            X_train_bundle, X_test_bundle, y_train_scaled, y_train_original, y_test_original,
            scaler_y, best_config, seed, args.epochs, args.patience,
            args.validation_size, name,
            save_model_path=dirs["models"] / f"{name}.keras",
            save_history_path=dirs["histories"] / f"history_{name}.csv",
        )
        tuned_seed_predictions[name] = result["test_prediction"]
        seed_row = {
            "Model": name, "Seed": seed,
            "Validation_RMSE": result["val_rmse"], "Validation_R2": result["val_r2"],
            "Epochs_trained": result["epochs_trained"],
        }
        seed_row.update(metrics_row(name, y_test_original, result["test_prediction"],
                                    family="tuned_seed_replica", selected_by="best_optuna_config"))
        seed_records.append(seed_row)
        metrics.append(seed_row.copy())
        predictions[name] = result["test_prediction"]
        print(f"  -> {name}: val RMSE={result['val_rmse']:.4f} | test R²={seed_row['R2']:.4f}")

    seeds_df = pd.DataFrame(seed_records).sort_values("Validation_RMSE")
    seeds_df.to_csv(dirs["tables"] / "tuned_seed_replicas.csv", index=False)

    # Validation-selected best single seed
    best_seed_name = str(seeds_df.iloc[0]["Model"])
    predictions["DL_Tuned_BestValidationSeed"] = tuned_seed_predictions[best_seed_name]
    best_seed_row = metrics_row("DL_Tuned_BestValidationSeed", y_test_original,
                                predictions["DL_Tuned_BestValidationSeed"],
                                family="validation_selected_DL", selected_by="minimum_validation_RMSE")
    metrics.append(best_seed_row)

    # Validation-selected top-k seed ensemble
    top_k = min(args.top_k_seeds, len(seeds_df))
    top_seed_names = seeds_df.head(top_k)["Model"].tolist()
    predictions["DL_Tuned_TopKSeed_Ensemble"] = np.mean(
        np.column_stack([tuned_seed_predictions[x] for x in top_seed_names]), axis=1
    )
    top_k_row = metrics_row("DL_Tuned_TopKSeed_Ensemble", y_test_original,
                            predictions["DL_Tuned_TopKSeed_Ensemble"],
                            family="validation_selected_DL_ensemble",
                            selected_by=f"top_{top_k}_validation_RMSE_seeds")
    metrics.append(top_k_row)

    # All-seed ensemble (diagnostic reference)
    predictions["DL_Tuned_AllSeed_Ensemble_DIAGNOSTIC"] = np.mean(
        np.column_stack(list(tuned_seed_predictions.values())), axis=1
    )
    all_seed_row = metrics_row("DL_Tuned_AllSeed_Ensemble_DIAGNOSTIC", y_test_original,
                               predictions["DL_Tuned_AllSeed_Ensemble_DIAGNOSTIC"],
                               family="DL_ensemble_diagnostic", selected_by="all_tuned_seed_replicas")
    metrics.append(all_seed_row)

    save_json({
        "best_config": asdict(best_config),
        "best_validation_seed": best_seed_name,
        "top_k_validation_seeds": top_seed_names,
        "note": "Model and ensemble selection used validation RMSE only; held-out test metrics are descriptive.",
    }, dirs["models"] / "optimized_selection_manifest.json")

    # 4) Save outputs
    metrics_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    metrics_df.to_csv(dirs["tables"] / "model_metrics.csv", index=False)
    print("\n[RESULTS] Held-out test metrics (selection was validation-only)")
    show_cols = [c for c in ["Model", "Family", "Selected_by", "R2", "RMSE", "MAE", "Bias_mean_residual"] if c in metrics_df.columns]
    print(metrics_df[show_cols].to_string(index=False))

    wide_df, long_df = make_prediction_tables(metadata_test, y_test_original, predictions)
    wide_df.to_csv(dirs["tables"] / "test_predictions_wide.csv", index=False)
    save_error_tables(long_df, predictions, y_test_original, dirs, args.top_hard_fraction)
    plot_metrics(metrics_df, dirs)
    rdkit_structural_analysis(metadata_test, metadata_train, predictions, y_test_original, dirs, args)

    joblib.dump({
        "predictions": predictions,
        "metrics": metrics_df,
        "best_config": asdict(best_config),
        "best_validation_seed": best_seed_name,
        "top_k_validation_seeds": top_seed_names,
        "preprocessing_bundle": args.bundle,
    }, dirs["base"] / "optimized_deep_learning_predictions_metrics.joblib")

    print("\n[DONE] Outputs saved under:", dirs["base"].resolve())


if __name__ == "__main__":
    main()
