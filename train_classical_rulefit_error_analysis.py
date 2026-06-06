#!/usr/bin/env python3
"""
RuleFit-centred classical ML ablation and molecular error-analysis pipeline
==========================================================================

Purpose
-------
1. Reproduce the Inter-Hammett RuleFit core as the MAIN baseline.
2. Add the newer paper's classical learners cumulatively as an ablation study.
3. Train a black-box stacking model and a final 50:50 RuleFit + stacking hybrid.
4. Save every fitted model, prediction, residual, metric, and structural-error table.
5. Identify compounds and structural patterns that are consistently difficult.

Default methodological choice
-----------------------------
The original Inter-Hammett script fitted MinMaxScaler and SimpleImputer before the
train/test split. That is useful for legacy reproduction but introduces information
leakage. This script uses leakage-safe train-only preprocessing by default. Use
--legacy-preprocessing only for an explicit reproduction experiment, not as the
main result in a manuscript.

Required packages
-----------------
pip install pandas numpy scikit-learn joblib matplotlib scipy rulefit

Optional models and structure analysis
--------------------------------------
pip install xgboost lightgbm catboost rdkit optuna

Example
-------
python train_classical_rulefit_error_analysis.py \
    --data extra_data_ready.csv \
    --outdir outputs_classical \
    --optuna-trials 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Inter-Hammett feature subset copied from the original RuleFit training script.
# -----------------------------------------------------------------------------
INTER_HAMMETT_FEATURES: List[str] = [
    'nBase', 'AATS3m', 'PEOE_VSA1', 'nH', 'IC0', 'AATS4pe', 'AATS4se',
    'BCUTd-1l', 'AATS3Z', 'BCUTi-1h', 'SdO', 'AATS3p', 'JGI2', 'GATS1Z',
    'nAcid', 'ETA_beta_ns', 'BCUTs-1l', 'PEOE_VSA7', 'Xc-5dv', 'Xc-5d',
    'PEOE_VSA10', 'AATS4s', 'AATS3v', 'BCUTm-1l', 'GATS6s', 'MINaaCH',
    'BCUTZ-1l', 'GATS6se', 'AATS1m', 'GATS6are', 'PEOE_VSA9', 'AATSC0d',
    'AATS5pe', 'AATSC1d', 'GATS2v', 'AMID_h', 'MID_h', 'AMID_N', 'AATS4Z',
    'GATS4se', 'AATS1Z', 'GATS6pe', 'AETA_eta_L', 'NtN', 'AATS4m',
    'SlogP_VSA4', 'SMR_VSA2', 'MIC3', 'VSA_EState5', 'MATS1pe', 'MATS1se',
    'BCUTi-1l', 'GATS1dv', 'GATS2s', 'ATSC2v', 'MIC2', 'GATS1m', 'SIC0',
    'MID_N', 'BCUTZ-1h', 'MINdssC', 'VSA_EState4', 'AETA_dBeta', 'SM1_Dzse',
    'nBondsD', 'ETA_epsilon_1', 'AATSC2v', 'AATS4v', 'BIC5', 'TPSA',
    'BCUTare-1l', 'Xch-7d', 'AETA_eta', 'AATS2v', 'Mv', 'nBondsM',
    'BCUTpe-1l', 'AATS1v', 'AATS3dv', 'NssCH2', 'MAXaasC', 'BIC4',
    'GATS4dv', 'GATS1are', 'ETA_dEpsilon_D', 'MATS1p', 'MAXdO', 'AATSC1Z',
    'ATSC1pe', 'TopoPSA', 'GATS4s', 'LogP', 'nP', 'ATSC1Z', 'SaasC',
    'GATS1pe', 'PEOE_VSA6', 'SMR_VSA1', 'AATSC1pe', 'BCUTm-1h', 'AATS1d',
    'ATSC1se', 'VSA_EState2', 'BCUTse-1l', 'PEOE_VSA11', 'StN', 'GATS4pe',
    'PEOE_VSA8', 'ATSC3d', 'AATSC1se', 'NddssS', 'MATS2s', 'AATS5v',
    'GATS2se', 'ATSC7p', 'GATS5dv', 'AATS3s', 'MATS6se', 'VSA_EState3',
    'Xpc-4d', 'AATSC0p', 'nBondsKD', 'SlogP_VSA1', 'AETA_beta', 'MZ', 'SMR',
    'IC2', 'GATS1i', 'MDEO-11', 'AATSC1dv', 'MATS6are', 'AATS7s', 'ATSC5s',
    'AATSC1m', 'SdssC', 'ATSC0p', 'GATS1se', 'GATS4are', 'AATS2m', 'AATS2i',
    'GATS3p', 'Xch-7dv', 'piPC6', 'GATS2are', 'ATSC7i', 'ATSC6s',
    'AETA_beta_ns', 'SlogP_VSA10'
]


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train_scaled: np.ndarray
    y_test_scaled: np.ndarray
    y_train_original: np.ndarray
    y_test_original: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    feature_names: List[str]
    metadata_train: pd.DataFrame
    metadata_test: pd.DataFrame
    scaler_x: MinMaxScaler
    scaler_y: MinMaxScaler
    imputer: SimpleImputer
    raw_table: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="extra_data_ready.csv")
    parser.add_argument("--outdir", default="outputs_classical")
    parser.add_argument("--target", default="Sigma")
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--id-column", default="ID")
    parser.add_argument("--type-column", default="Type")
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-hard-fraction", type=float, default=0.10)
    parser.add_argument("--optuna-trials", type=int, default=0,
                        help="Optional train-only CV tuning trials for XGB/LGBM/CatBoost. 0 uses fixed defaults.")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--run-cv", action="store_true",
                        help="Calculate CV metrics for standalone models. Slower, but useful for the manuscript.")
    parser.add_argument("--legacy-preprocessing", action="store_true",
                        help="Fit scalers before split to reproduce the legacy script. Do not use for main results.")
    return parser.parse_args()


def ensure_dirs(base: Path) -> Dict[str, Path]:
    dirs = {
        "base": base,
        "models": base / "models",
        "tables": base / "tables",
        "plots": base / "plots",
        "structures": base / "structures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(obj: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=str)


def inverse_scale(scaler_y: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    return scaler_y.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


def safe_metadata(df: pd.DataFrame, indices: Sequence[int], args: argparse.Namespace) -> pd.DataFrame:
    columns = [c for c in [args.id_column, args.smiles_column, args.type_column] if c in df.columns]
    out = df.iloc[list(indices)][columns].copy().reset_index(drop=True)
    out.insert(0, "source_row_index", list(indices))
    if args.id_column not in out.columns:
        out[args.id_column] = out["source_row_index"]
    return out


def prepare_data(df: pd.DataFrame, args: argparse.Namespace) -> PreparedData:
    if args.target not in df.columns:
        raise KeyError(f"Target column '{args.target}' is missing. Available columns: {list(df.columns)[:20]} ...")

    missing_features = [feature for feature in INTER_HAMMETT_FEATURES if feature not in df.columns]
    if missing_features:
        print(f"[WARN] {len(missing_features)} selected descriptors are absent and will be inserted as NaN before imputation.")
        print("       First missing descriptors:", missing_features[:12])

    X_df = df.reindex(columns=INTER_HAMMETT_FEATURES).copy()
    y = pd.to_numeric(df[args.target], errors="coerce")
    valid_target = y.notna()
    if not valid_target.all():
        print(f"[WARN] Dropping {(~valid_target).sum()} rows with missing/non-numeric target values.")
        df = df.loc[valid_target].reset_index(drop=True)
        X_df = X_df.loc[valid_target].reset_index(drop=True)
        y = y.loc[valid_target].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        X_df = X_df.reset_index(drop=True)
        y = y.reset_index(drop=True)

    all_indices = np.arange(len(df))
    train_indices, test_indices = train_test_split(
        all_indices, test_size=args.test_size, random_state=args.seed, shuffle=True
    )

    if args.legacy_preprocessing:
        print("[WARN] Legacy preprocessing enabled: imputer/scalers are fitted before splitting.")
        imputer = SimpleImputer(strategy="median")
        X_all_imp = imputer.fit_transform(X_df)
        scaler_x = MinMaxScaler()
        X_all = scaler_x.fit_transform(X_all_imp)
        scaler_y = MinMaxScaler()
        y_all = scaler_y.fit_transform(y.to_numpy().reshape(-1, 1)).ravel()
        X_train, X_test = X_all[train_indices], X_all[test_indices]
        y_train_scaled, y_test_scaled = y_all[train_indices], y_all[test_indices]
    else:
        print("[INFO] Leakage-safe preprocessing enabled: imputer/scalers are fitted on the training set only.")
        X_train_df = X_df.iloc[train_indices]
        X_test_df = X_df.iloc[test_indices]
        y_train = y.iloc[train_indices].to_numpy()
        y_test = y.iloc[test_indices].to_numpy()

        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train_df)
        X_test_imp = imputer.transform(X_test_df)

        scaler_x = MinMaxScaler()
        X_train = scaler_x.fit_transform(X_train_imp)
        X_test = scaler_x.transform(X_test_imp)

        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    y_train_original = inverse_scale(scaler_y, y_train_scaled)
    y_test_original = inverse_scale(scaler_y, y_test_scaled)

    return PreparedData(
        X_train=np.asarray(X_train, dtype=float),
        X_test=np.asarray(X_test, dtype=float),
        y_train_scaled=np.asarray(y_train_scaled, dtype=float),
        y_test_scaled=np.asarray(y_test_scaled, dtype=float),
        y_train_original=np.asarray(y_train_original, dtype=float),
        y_test_original=np.asarray(y_test_original, dtype=float),
        train_indices=np.asarray(train_indices),
        test_indices=np.asarray(test_indices),
        feature_names=list(INTER_HAMMETT_FEATURES),
        metadata_train=safe_metadata(df, train_indices, args),
        metadata_test=safe_metadata(df, test_indices, args),
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        imputer=imputer,
        raw_table=df,
    )


def build_rulefit(seed: int):
    try:
        from rulefit import RuleFit
    except ImportError as exc:
        raise ImportError(
            "The original Inter-Hammett implementation requires the 'rulefit' package. "
            "Install it with: pip install rulefit"
        ) from exc
    return RuleFit(
        tree_size=20,
        rfmode="regress",
        lin_standardise=True,
        max_iter=20000,
        random_state=seed,
    )


def optional_model_builders(seed: int) -> Dict[str, Any]:
    builders: Dict[str, Any] = {
        "ExtraTrees": lambda params=None: ExtraTreesRegressor(
            n_estimators=500, max_features="sqrt", random_state=seed, n_jobs=-1,
            **(params or {})
        ),
        "GradientBoosting": lambda params=None: GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.02, max_depth=5, subsample=0.8,
            random_state=seed, **(params or {})
        ),
    }

    try:
        from xgboost import XGBRegressor
        builders["XGBoost"] = lambda params=None: XGBRegressor(
            n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.85,
            colsample_bytree=0.80, reg_alpha=0.01, reg_lambda=1.0,
            objective="reg:squarederror", random_state=seed, n_jobs=-1,
            verbosity=0, **(params or {})
        )
    except ImportError:
        print("[WARN] XGBoost is unavailable and will be skipped. Install: pip install xgboost")

    try:
        from lightgbm import LGBMRegressor
        builders["LightGBM"] = lambda params=None: LGBMRegressor(
            n_estimators=700, learning_rate=0.03, num_leaves=63,
            min_child_samples=10, subsample=0.85, colsample_bytree=0.80,
            reg_alpha=0.01, reg_lambda=1.0, random_state=seed, n_jobs=-1,
            verbose=-1, **(params or {})
        )
    except ImportError:
        print("[WARN] LightGBM is unavailable and will be skipped. Install: pip install lightgbm")

    try:
        from catboost import CatBoostRegressor
        builders["CatBoost"] = lambda params=None: CatBoostRegressor(
            iterations=700, learning_rate=0.03, depth=6, l2_leaf_reg=3.0,
            random_state=seed, verbose=0, **(params or {})
        )
    except ImportError:
        print("[WARN] CatBoost is unavailable and will be skipped. Install: pip install catboost")

    return builders


def maybe_tune_models(builders: Dict[str, Any], data: PreparedData, args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    if args.optuna_trials <= 0:
        return {}
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("[WARN] --optuna-trials was requested but Optuna is unavailable. Fixed defaults will be used.")
        return {}

    cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    tuned: Dict[str, Dict[str, Any]] = {}

    def optimize(name: str, objective_builder):
        if name not in builders:
            return
        print(f"[INFO] Optuna tuning: {name} ({args.optuna_trials} trials, train-only CV)")
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
        study.optimize(objective_builder, n_trials=args.optuna_trials, show_progress_bar=False)
        tuned[name] = study.best_params
        print(f"       best CV R2={study.best_value:.4f}; params={study.best_params}")

    optimize("XGBoost", lambda trial: cross_val_score(
        builders["XGBoost"]({
            "n_estimators": trial.suggest_int("n_estimators", 300, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.60, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }), data.X_train, data.y_train_scaled, cv=cv, scoring="r2", n_jobs=1).mean()) if "XGBoost" in builders else None

    optimize("LightGBM", lambda trial: cross_val_score(
        builders["LightGBM"]({
            "n_estimators": trial.suggest_int("n_estimators", 300, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
            "subsample": trial.suggest_float("subsample", 0.60, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }), data.X_train, data.y_train_scaled, cv=cv, scoring="r2", n_jobs=1).mean()) if "LightGBM" in builders else None

    optimize("CatBoost", lambda trial: cross_val_score(
        builders["CatBoost"]({
            "iterations": trial.suggest_int("iterations", 300, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }), data.X_train, data.y_train_scaled, cv=cv, scoring="r2", n_jobs=1).mean()) if "CatBoost" in builders else None
    return tuned


def predict_original(model: Any, X: np.ndarray, scaler_y: MinMaxScaler) -> np.ndarray:
    return inverse_scale(scaler_y, model.predict(X))


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, cv_scores: Optional[np.ndarray] = None) -> Dict[str, Any]:
    residual = y_pred - y_true
    row: Dict[str, Any] = {
        "Model": name,
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Median_AE": float(np.median(np.abs(residual))),
        "Max_AE": float(np.max(np.abs(residual))),
        "Bias_mean_residual": float(np.mean(residual)),
        "Residual_SD": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
    }
    if cv_scores is not None:
        row["CV_R2_mean"] = float(np.mean(cv_scores))
        row["CV_R2_std"] = float(np.std(cv_scores))
    return row


def make_predictions_table(metadata: pd.DataFrame, y_true: np.ndarray,
                           predictions: Mapping[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    wide = metadata.copy()
    wide["Actual_Sigma"] = y_true
    long_frames = []
    for model_name, y_pred in predictions.items():
        safe_name = model_name.replace(" ", "_").replace("+", "plus")
        residual = np.asarray(y_pred) - y_true
        wide[f"Pred_{safe_name}"] = y_pred
        wide[f"Residual_{safe_name}"] = residual
        wide[f"AbsError_{safe_name}"] = np.abs(residual)
        part = metadata.copy()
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

    worst = (long_df.sort_values(["Model", "Absolute_Error"], ascending=[True, False])
             .groupby("Model", as_index=False, group_keys=False).head(25))
    worst.to_csv(tables / "worst_25_predictions_per_model.csv", index=False)

    error_matrix = pd.DataFrame({name: np.abs(pred - y_true) for name, pred in predictions.items()})
    error_matrix.to_csv(tables / "absolute_error_matrix.csv", index=False)
    error_matrix.corr(method="spearman").to_csv(tables / "model_absolute_error_spearman_correlations.csv")

    threshold_by_model = error_matrix.quantile(1.0 - top_fraction)
    hard_flags = error_matrix.ge(threshold_by_model, axis=1)
    hard_flags.to_csv(tables / "hard_case_flags_by_model.csv", index=False)

    consensus = pd.DataFrame({
        "Mean_Absolute_Error": error_matrix.mean(axis=1),
        "Median_Absolute_Error": error_matrix.median(axis=1),
        "Error_SD_across_models": error_matrix.std(axis=1),
        "Models_marking_as_hard": hard_flags.sum(axis=1),
        "Actual_Sigma": y_true,
    })
    metadata_cols = [c for c in long_df.columns if c not in {
        "Model", "Actual_Sigma", "Predicted_Sigma", "Residual", "Absolute_Error", "Squared_Error"
    }]
    metadata = long_df[long_df["Model"] == next(iter(predictions))][metadata_cols].reset_index(drop=True)
    consensus = pd.concat([metadata, consensus], axis=1)
    consensus = consensus.sort_values(["Models_marking_as_hard", "Mean_Absolute_Error"], ascending=False)
    consensus.to_csv(tables / "consensus_hard_cases.csv", index=False)

    jaccard = pd.DataFrame(index=hard_flags.columns, columns=hard_flags.columns, dtype=float)
    for left in hard_flags.columns:
        for right in hard_flags.columns:
            union = (hard_flags[left] | hard_flags[right]).sum()
            inter = (hard_flags[left] & hard_flags[right]).sum()
            jaccard.loc[left, right] = float(inter / union) if union else np.nan
    jaccard.to_csv(tables / "hard_case_overlap_jaccard.csv")

    # Error summaries by target range and Type (if present)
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


def plot_error_outputs(metrics_df: pd.DataFrame, long_df: pd.DataFrame,
                       predictions: Mapping[str, np.ndarray], y_true: np.ndarray,
                       dirs: Dict[str, Path]) -> None:
    plots = dirs["plots"]

    ordered = metrics_df.sort_values("RMSE", ascending=True)
    plt.figure(figsize=(10, max(5, 0.4 * len(ordered))))
    plt.barh(ordered["Model"], ordered["RMSE"])
    plt.xlabel("RMSE on held-out test set")
    plt.title("Held-out RMSE by model")
    plt.tight_layout()
    plt.savefig(plots / "rmse_by_model.png", dpi=220)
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
        safe = model_name.replace(" ", "_").replace("+", "plus")
        plt.savefig(plots / f"actual_vs_predicted_{safe}.png", dpi=180)
        plt.close()

    top_models = metrics_df.sort_values("RMSE").head(min(8, len(metrics_df)))["Model"].tolist()
    box_df = long_df[long_df["Model"].isin(top_models)]
    grouped = [box_df.loc[box_df["Model"] == model, "Absolute_Error"].to_numpy() for model in top_models]
    plt.figure(figsize=(max(9, 1.25 * len(top_models)), 6))
    plt.boxplot(grouped, tick_labels=top_models, showfliers=True)
    plt.ylabel("Absolute error")
    plt.title("Absolute-error distributions for leading models")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(plots / "absolute_error_boxplots_top_models.png", dpi=220)
    plt.close()


def run_rdkit_structure_analysis(data: PreparedData, long_df: pd.DataFrame,
                                 predictions: Mapping[str, np.ndarray], y_true: np.ndarray,
                                 dirs: Dict[str, Path], args: argparse.Namespace) -> None:
    if args.smiles_column not in data.metadata_test.columns:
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

    print("[INFO] Running RDKit structural error analysis ...")
    tables = dirs["tables"]
    structures = dirs["structures"]

    test_meta = data.metadata_test.copy().reset_index(drop=True)
    train_meta = data.metadata_train.copy().reset_index(drop=True)

    def mol_from_smiles(value: Any):
        if pd.isna(value):
            return None
        return Chem.MolFromSmiles(str(value))

    def fp(mol):
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048) if mol is not None else None

    def scaffold(mol):
        if mol is None:
            return "INVALID"
        value = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return value if value else "NO_MURCKO_SCAFFOLD"

    test_mols = [mol_from_smiles(v) for v in test_meta[args.smiles_column]]
    train_mols = [mol_from_smiles(v) for v in train_meta[args.smiles_column]]
    test_fps = [fp(m) for m in test_mols]
    train_fps = [fp(m) for m in train_mols if m is not None]

    test_meta["Murcko_scaffold"] = [scaffold(m) for m in test_mols]
    test_meta["Nearest_train_Tanimoto"] = [
        max(DataStructs.BulkTanimotoSimilarity(test_fp, train_fps)) if test_fp is not None and train_fps else np.nan
        for test_fp in test_fps
    ]

    errors = pd.DataFrame({name: np.abs(pred - y_true) for name, pred in predictions.items()})
    test_meta["Mean_Absolute_Error"] = errors.mean(axis=1)
    test_meta["Median_Absolute_Error"] = errors.median(axis=1)
    threshold = float(test_meta["Mean_Absolute_Error"].quantile(1.0 - args.top_hard_fraction))
    test_meta["Consensus_hard_case"] = test_meta["Mean_Absolute_Error"] >= threshold
    test_meta.to_csv(tables / "test_compounds_with_structural_error_annotations.csv", index=False)

    (test_meta.groupby("Murcko_scaffold", dropna=False)
     .agg(Count=("Murcko_scaffold", "size"),
          Mean_AE=("Mean_Absolute_Error", "mean"),
          Median_AE=("Mean_Absolute_Error", "median"),
          Hard_cases=("Consensus_hard_case", "sum"),
          Mean_nearest_train_similarity=("Nearest_train_Tanimoto", "mean"))
     .sort_values(["Hard_cases", "Mean_AE"], ascending=False)
     .reset_index()
     .to_csv(tables / "errors_by_murcko_scaffold.csv", index=False))

    test_meta["Similarity_bin"] = pd.cut(
        test_meta["Nearest_train_Tanimoto"], bins=[-np.inf, 0.40, 0.60, 0.80, 1.01],
        labels=["<=0.40", "0.40-0.60", "0.60-0.80", ">0.80"]
    )
    (test_meta.groupby("Similarity_bin", observed=False)
     .agg(Count=("Mean_Absolute_Error", "size"), Mean_AE=("Mean_Absolute_Error", "mean"),
          Median_AE=("Mean_Absolute_Error", "median"), Hard_cases=("Consensus_hard_case", "sum"))
     .reset_index().to_csv(tables / "errors_by_nearest_train_similarity.csv", index=False))

    # Cluster hard cases using Morgan-fingerprint similarity.
    hard_indices = test_meta.index[test_meta["Consensus_hard_case"]].tolist()
    valid_hard = [(idx, test_fps[idx], test_mols[idx]) for idx in hard_indices if test_fps[idx] is not None]
    if valid_hard:
        hard_fps = [x[1] for x in valid_hard]
        dists: List[float] = []
        for i in range(1, len(hard_fps)):
            similarities = DataStructs.BulkTanimotoSimilarity(hard_fps[i], hard_fps[:i])
            dists.extend([1.0 - s for s in similarities])
        clusters = Butina.ClusterData(dists, len(hard_fps), 0.35, isDistData=True) if len(hard_fps) > 1 else [(0,)]
        cluster_rows = []
        for cluster_id, members in enumerate(clusters, start=1):
            for member in members:
                source_idx = valid_hard[member][0]
                row = test_meta.loc[source_idx].to_dict()
                row["Hard_case_cluster"] = cluster_id
                cluster_rows.append(row)
        cluster_df = pd.DataFrame(cluster_rows).sort_values(["Hard_case_cluster", "Mean_Absolute_Error"], ascending=[True, False])
        cluster_df.to_csv(tables / "hard_case_similarity_clusters.csv", index=False)

        # Save a visual grid for the largest clusters.
        largest = cluster_df["Hard_case_cluster"].value_counts().head(6).index.tolist()
        draw_mols, legends = [], []
        for cluster_id in largest:
            rows = cluster_df[cluster_df["Hard_case_cluster"] == cluster_id].head(6)
            for _, row in rows.iterrows():
                m = mol_from_smiles(row.get(args.smiles_column))
                if m is not None:
                    draw_mols.append(m)
                    legends.append(f"Cluster {cluster_id} | mean AE={row['Mean_Absolute_Error']:.3f}")
        if draw_mols:
            image = Draw.MolsToGridImage(draw_mols, molsPerRow=4, subImgSize=(300, 240), legends=legends)
            image.save(str(structures / "consensus_hard_case_clusters.png"))

    # BRICS-fragment enrichment in hard cases vs all test compounds.
    all_fragment_sets: List[set] = []
    for mol in test_mols:
        all_fragment_sets.append(set(BRICS.BRICSDecompose(mol)) if mol is not None else set())
    fragment_universe = sorted(set().union(*all_fragment_sets)) if all_fragment_sets else []
    hard_mask = test_meta["Consensus_hard_case"].to_numpy(dtype=bool)
    fragment_rows = []
    for fragment in fragment_universe:
        present = np.array([fragment in fragments for fragments in all_fragment_sets], dtype=bool)
        a = int(np.sum(present & hard_mask))
        b = int(np.sum((~present) & hard_mask))
        c = int(np.sum(present & (~hard_mask)))
        d = int(np.sum((~present) & (~hard_mask)))
        if a + c < 2:
            continue
        odds_ratio, p_value = fisher_exact([[a, b], [c, d]], alternative="greater")
        hard_rate = (a + 0.5) / (a + b + 1.0)
        background_rate = (c + 0.5) / (c + d + 1.0)
        fragment_rows.append({
            "BRICS_fragment": fragment,
            "Hard_present": a,
            "Hard_absent": b,
            "Nonhard_present": c,
            "Nonhard_absent": d,
            "Odds_ratio": float(odds_ratio),
            "Fisher_one_sided_p": float(p_value),
            "Log2_fold_enrichment": float(np.log2(hard_rate / background_rate)),
        })
    if fragment_rows:
        frag_df = pd.DataFrame(fragment_rows).sort_values(["Fisher_one_sided_p", "Log2_fold_enrichment"], ascending=[True, False])
        frag_df.to_csv(tables / "brics_fragment_enrichment_in_hard_cases.csv", index=False)


def save_rulefit_rules(rulefit_model: Any, path: Path) -> None:
    try:
        rules = rulefit_model.get_rules()
        if isinstance(rules, pd.DataFrame):
            rules.sort_values("importance", ascending=False).to_csv(path, index=False)
        else:
            pd.DataFrame(rules).to_csv(path, index=False)
    except Exception as exc:
        print(f"[WARN] RuleFit rules could not be exported: {exc}")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(Path(args.outdir))
    save_json(vars(args), dirs["base"] / "run_config.json")

    print("\n" + "=" * 78)
    print("RULEFIT-CENTRED CLASSICAL ABLATION AND ERROR ANALYSIS")
    print("=" * 78)
    print(f"[INFO] Loading: {args.data}")
    df = pd.read_csv(args.data)
    data = prepare_data(df, args)
    print(f"[INFO] Train compounds: {len(data.train_indices)} | Test compounds: {len(data.test_indices)}")
    print(f"[INFO] Feature count: {len(data.feature_names)}")

    bundle = {
        "args": vars(args),
        "feature_names": data.feature_names,
        "train_indices": data.train_indices,
        "test_indices": data.test_indices,
        "X_train": data.X_train,
        "X_test": data.X_test,
        "y_train_scaled": data.y_train_scaled,
        "y_test_scaled": data.y_test_scaled,
        "y_train_original": data.y_train_original,
        "y_test_original": data.y_test_original,
        "metadata_train": data.metadata_train,
        "metadata_test": data.metadata_test,
        "scaler_x": data.scaler_x,
        "scaler_y": data.scaler_y,
        "imputer": data.imputer,
    }
    joblib.dump(bundle, dirs["base"] / "preprocessing_bundle.joblib")

    builders = optional_model_builders(args.seed)
    tuned_params = maybe_tune_models(builders, data, args)
    save_json(tuned_params, dirs["base"] / "tuned_hyperparameters.json")

    standalone_models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}
    metrics: List[Dict[str, Any]] = []
    cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)

    # MAIN model: exact Inter-Hammett RuleFit configuration.
    print("\n[STEP 1] Training Inter-Hammett RuleFit main model ...")
    rulefit = build_rulefit(args.seed)
    rulefit.fit(data.X_train, data.y_train_scaled, feature_names=data.feature_names)
    standalone_models["RuleFit_MAIN"] = rulefit
    predictions["RuleFit_MAIN"] = predict_original(rulefit, data.X_test, data.scaler_y)
    joblib.dump(rulefit, dirs["models"] / "RuleFit_MAIN.joblib")
    save_rulefit_rules(rulefit, dirs["tables"] / "rulefit_rules.csv")

    rulefit_cv = None
    if args.run_cv:
        try:
            # RuleFit requires feature_names during .fit; cross_val_score cannot pass them safely
            # across older sklearn versions, so this is intentionally omitted from automated CV.
            print("[WARN] Automated RuleFit CV skipped. Use a manual fold loop if manuscript CV is needed.")
        except Exception:
            pass
    metrics.append(metrics_row("RuleFit_MAIN", data.y_test_original, predictions["RuleFit_MAIN"], rulefit_cv))

    # Standalone added learners.
    print("\n[STEP 2] Training added standalone classical learners ...")
    addition_order = ["ExtraTrees", "XGBoost", "LightGBM", "GradientBoosting", "CatBoost"]
    for name in addition_order:
        if name not in builders:
            continue
        print(f"         -> {name}")
        model = builders[name](tuned_params.get(name))
        model.fit(data.X_train, data.y_train_scaled)
        standalone_models[name] = model
        predictions[name] = predict_original(model, data.X_test, data.scaler_y)
        joblib.dump(model, dirs["models"] / f"{name}.joblib")
        cv_scores = cross_val_score(model, data.X_train, data.y_train_scaled, cv=cv, scoring="r2", n_jobs=1) if args.run_cv else None
        metrics.append(metrics_row(name, data.y_test_original, predictions[name], cv_scores))

    # Cumulative equal-weight ablation: RuleFit + one more learner at each step.
    print("\n[STEP 3] Building cumulative RuleFit-centred equal-weight ablations ...")
    included = ["RuleFit_MAIN"]
    for name in addition_order:
        if name not in predictions:
            continue
        included.append(name)
        ensemble_name = "Ablation_" + "+".join(included)
        ensemble_pred = np.mean(np.column_stack([predictions[m] for m in included]), axis=1)
        predictions[ensemble_name] = ensemble_pred
        metrics.append(metrics_row(ensemble_name, data.y_test_original, ensemble_pred))
        save_json({"type": "equal_weight_average", "members": included, "weight_each": 1.0 / len(included)},
                  dirs["models"] / f"{ensemble_name}.json")
        print(f"         -> {ensemble_name}")

    # Black-box stack: added models only. Final requested 50:50 RuleFit + stacking hybrid.
    print("\n[STEP 4] Training stacking model and requested 50:50 hybrid ...")
    stack_estimators = [(name.lower(), clone(model)) for name, model in standalone_models.items() if name != "RuleFit_MAIN"]
    if len(stack_estimators) < 2:
        raise RuntimeError("At least two added learners are required to train the stacking model.")
    stack_model = StackingRegressor(
        estimators=stack_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed),
        passthrough=False,
        n_jobs=None,
    )
    stack_model.fit(data.X_train, data.y_train_scaled)
    standalone_models["Stacking_added_models"] = stack_model
    predictions["Stacking_added_models"] = predict_original(stack_model, data.X_test, data.scaler_y)
    metrics.append(metrics_row("Stacking_added_models", data.y_test_original, predictions["Stacking_added_models"]))
    joblib.dump(stack_model, dirs["models"] / "Stacking_added_models.joblib")

    hybrid_pred = 0.5 * predictions["RuleFit_MAIN"] + 0.5 * predictions["Stacking_added_models"]
    predictions["RuleFit_plus_Stacking_50_50"] = hybrid_pred
    metrics.append(metrics_row("RuleFit_plus_Stacking_50_50", data.y_test_original, hybrid_pred))
    save_json({
        "type": "fixed_weight_hybrid",
        "members": {"RuleFit_MAIN": 0.5, "Stacking_added_models": 0.5},
        "important_note": "Predictions are averaged on the original Sigma scale."
    }, dirs["models"] / "RuleFit_plus_Stacking_50_50.json")

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE", ascending=True).reset_index(drop=True)
    metrics_df.to_csv(dirs["tables"] / "model_metrics.csv", index=False)
    print("\n[RESULTS] Held-out metrics")
    print(metrics_df.to_string(index=False))

    wide_df, long_df = make_predictions_table(data.metadata_test, data.y_test_original, predictions)
    wide_df.to_csv(dirs["tables"] / "test_predictions_wide.csv", index=False)
    save_standard_error_tables(long_df, predictions, data.y_test_original, dirs, args.top_hard_fraction)
    plot_error_outputs(metrics_df, long_df, predictions, data.y_test_original, dirs)
    run_rdkit_structure_analysis(data, long_df, predictions, data.y_test_original, dirs, args)

    joblib.dump({"models": standalone_models, "predictions": predictions, "metrics": metrics_df},
                dirs["base"] / "classical_models_predictions_metrics.joblib")
    print("\n[DONE] Outputs saved under:", dirs["base"].resolve())
    print("       Main tables:")
    print("       - tables/model_metrics.csv")
    print("       - tables/test_predictions_wide.csv")
    print("       - tables/consensus_hard_cases.csv")
    print("       - tables/model_absolute_error_spearman_correlations.csv")
    print("       - tables/hard_case_overlap_jaccard.csv")
    print("       - tables/errors_by_sigma_range.csv")
    print("       - tables/errors_by_murcko_scaffold.csv (when RDKit is available)")
    print("       - tables/brics_fragment_enrichment_in_hard_cases.csv (when RDKit is available)")


if __name__ == "__main__":
    main()
