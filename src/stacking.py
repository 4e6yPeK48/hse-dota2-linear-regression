from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import cudf
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features_v2 import FeatureBuilderV2
from src.models import (
    compute_binary_metrics,
    create_model,
    fit_model,
    predict_proba_binary,
)
from src.validation import apply_training_policy, build_time_folds, run_rolling_time_cv


def _prepare_meta_features(matches_df: cudf.DataFrame) -> pd.DataFrame:
    pdf = matches_df[["match_id", "date", "avg_mmr"]].to_pandas().copy()
    pdf["date"] = pd.to_datetime(pdf["date"])
    patch_date = pd.Timestamp("2024-05-23")
    delta = (pdf["date"] - patch_date).dt.days.fillna(0).astype(np.int32)
    delta_nonneg = np.maximum(delta, 0)

    pdf["meta_is_post_patch"] = (pdf["date"] >= patch_date).astype(np.int8)
    pdf["meta_days_since_patch"] = delta_nonneg.astype(np.int32)
    pdf["meta_avg_mmr"] = (
        pd.to_numeric(pdf["avg_mmr"], errors="coerce")
        .fillna(pdf["avg_mmr"].median() if pdf["avg_mmr"].notna().any() else 0.0)
        .astype(np.float32)
    )

    return pdf[
        ["match_id", "meta_is_post_patch", "meta_days_since_patch", "meta_avg_mmr"]
    ]


def build_base_oof_and_test_preds(
    train_matches: cudf.DataFrame,
    test_matches: cudf.DataFrame,
    player_df: cudf.DataFrame,
    heroes_df: cudf.DataFrame,
    cfg,
    base_model_names: List[str],
) -> Dict:
    y_train = train_matches[cfg.target_col].astype("int32")
    y_train_np = y_train.to_pandas().to_numpy()

    oof_pdf = pd.DataFrame({"match_id": train_matches["match_id"].to_pandas()})
    test_pdf = pd.DataFrame({"match_id": test_matches["match_id"].to_pandas()})
    base_cv = {}

    base_bundles = []

    for model_name in base_model_names:
        model_cfg = replace(cfg, model_name=model_name)

        cv_result = run_rolling_time_cv(
            matches_train=train_matches,
            player_df=player_df,
            heroes_df=heroes_df,
            cfg=model_cfg,
            model_name=model_name,
        )
        base_cv[model_name] = cv_result

        oof_col = f"pred__{model_name}"
        oof_pdf[oof_col] = cv_result["oof"]["oof_pred"].to_pandas().to_numpy()

        train_for_fit, sample_weight = apply_training_policy(
            train_matches,
            model_cfg,
            reference_end_date=train_matches["date"].max(),
        )

        builder = FeatureBuilderV2(model_cfg)
        X_train, _, _, _ = builder.fit_transform(train_for_fit, player_df, heroes_df)
        X_test, _, _, _ = builder.transform(test_matches, player_df, heroes_df)

        y_train_fit = train_for_fit[cfg.target_col].astype("int32")
        model = create_model(model_cfg, model_name)
        fit_model(model, X_train, y_train_fit, sample_weight=sample_weight)

        test_pred = predict_proba_binary(model, X_test)
        test_pdf[oof_col] = test_pred

        base_bundles.append(
            {
                "model_name": model_name,
                "model": model,
                "feature_builder": builder,
            }
        )

    return {
        "oof_pdf": oof_pdf,
        "test_pdf": test_pdf,
        "base_cv": base_cv,
        "base_bundles": base_bundles,
    }


def run_stacking_cv(
    train_matches: cudf.DataFrame,
    oof_pdf: pd.DataFrame,
    cfg,
    base_model_names: List[str],
) -> Dict:
    meta_feats = _prepare_meta_features(train_matches)
    pdf = meta_feats.merge(oof_pdf, on="match_id", how="left")
    y = train_matches[cfg.target_col].to_pandas().to_numpy()

    base_cols = [f"pred__{name}" for name in base_model_names]
    meta_cols = base_cols + [
        "meta_is_post_patch",
        "meta_days_since_patch",
        "meta_avg_mmr",
    ]

    folds = build_time_folds(train_matches, cfg)
    oof_meta = np.full(len(train_matches), np.nan, dtype=np.float32)
    fold_metrics = []

    for fold in folds:
        train_idx = fold["train_idx"]
        valid_idx = fold["valid_idx"]

        train_part = pdf.iloc[train_idx].copy()
        valid_part = pdf.iloc[valid_idx].copy()

        train_mask = train_part[base_cols].notna().all(axis=1)
        valid_mask = valid_part[base_cols].notna().all(axis=1)

        train_part = train_part.loc[train_mask].copy()
        valid_part = valid_part.loc[valid_mask].copy()

        if len(train_part) == 0 or len(valid_part) == 0:
            continue

        meta_model = LogisticRegression(
            C=cfg.meta_C,
            max_iter=5000,
            solver="lbfgs",
        )
        meta_model.fit(train_part[meta_cols], y[train_part.index])

        pred = meta_model.predict_proba(valid_part[meta_cols])[:, 1]
        oof_meta[valid_part.index.to_numpy()] = pred

        metrics = compute_binary_metrics(y[valid_part.index.to_numpy()], pred)

        fold_metrics.append(
            {
                "fold": int(fold["fold"]),
                "model_name": "stack_logreg_xgb",
                "gini": float(metrics["gini"]),
                "roc_auc": float(metrics["roc_auc"]),
                "n_train": int(len(train_part)),
                "n_valid": int(len(valid_part)),
                "train_date_min": str(train_matches.iloc[train_idx]["date"].min()),
                "train_date_max": str(train_matches.iloc[train_idx]["date"].max()),
                "valid_date_min": str(train_matches.iloc[valid_idx]["date"].min()),
                "valid_date_max": str(train_matches.iloc[valid_idx]["date"].max()),
            }
        )

    fold_gini = [m["gini"] for m in fold_metrics]
    fold_auc = [m["roc_auc"] for m in fold_metrics]

    patch_ts = pd.Timestamp(cfg.patch_date)
    post_patch_folds = [
        m for m in fold_metrics if pd.Timestamp(m["valid_date_min"]) >= patch_ts
    ]

    if post_patch_folds:
        selection_mean_gini = float(np.mean([m["gini"] for m in post_patch_folds]))
        selection_std_gini = float(np.std([m["gini"] for m in post_patch_folds]))
        selection_mean_roc_auc = float(
            np.mean([m["roc_auc"] for m in post_patch_folds])
        )
        selection_std_roc_auc = float(np.std([m["roc_auc"] for m in post_patch_folds]))
        selection_metric_name = "post_patch_mean_gini"
    else:
        selection_mean_gini = float(np.mean(fold_gini))
        selection_std_gini = float(np.std(fold_gini))
        selection_mean_roc_auc = float(np.mean(fold_auc))
        selection_std_roc_auc = float(np.std(fold_auc))
        selection_metric_name = "mean_gini"

    return {
        "folds": fold_metrics,
        "mean_gini": float(np.mean(fold_gini)),
        "std_gini": float(np.std(fold_gini)),
        "mean_roc_auc": float(np.mean(fold_auc)),
        "std_roc_auc": float(np.std(fold_auc)),
        "post_patch_n_folds": int(len(post_patch_folds)),
        "post_patch_mean_gini": (
            float(np.mean([m["gini"] for m in post_patch_folds]))
            if post_patch_folds
            else float("nan")
        ),
        "post_patch_std_gini": (
            float(np.std([m["gini"] for m in post_patch_folds]))
            if post_patch_folds
            else float("nan")
        ),
        "post_patch_mean_roc_auc": (
            float(np.mean([m["roc_auc"] for m in post_patch_folds]))
            if post_patch_folds
            else float("nan")
        ),
        "post_patch_std_roc_auc": (
            float(np.std([m["roc_auc"] for m in post_patch_folds]))
            if post_patch_folds
            else float("nan")
        ),
        "selection_metric_name": selection_metric_name,
        "selection_mean_gini": selection_mean_gini,
        "selection_std_gini": selection_std_gini,
        "selection_mean_roc_auc": selection_mean_roc_auc,
        "selection_std_roc_auc": selection_std_roc_auc,
        "oof": cudf.DataFrame(
            {
                "match_id": train_matches["match_id"],
                "oof_pred": oof_meta,
            }
        ),
        "meta_feature_names": meta_cols,
    }


def fit_final_stack_and_predict(
    train_matches: cudf.DataFrame,
    test_matches: cudf.DataFrame,
    oof_pdf: pd.DataFrame,
    test_pdf: pd.DataFrame,
    cfg,
    base_model_names: List[str],
):
    train_meta = _prepare_meta_features(train_matches).merge(
        oof_pdf, on="match_id", how="left"
    )
    test_meta = _prepare_meta_features(test_matches).merge(
        test_pdf, on="match_id", how="left"
    )

    base_cols = [f"pred__{name}" for name in base_model_names]
    meta_cols = base_cols + [
        "meta_is_post_patch",
        "meta_days_since_patch",
        "meta_avg_mmr",
    ]

    y_train = train_matches[cfg.target_col].to_pandas().to_numpy()
    fit_mask = train_meta[base_cols].notna().all(axis=1)

    meta_model = LogisticRegression(
        C=cfg.meta_C,
        max_iter=5000,
        solver="lbfgs",
    )
    meta_model.fit(train_meta.loc[fit_mask, meta_cols], y_train[fit_mask.to_numpy()])

    test_pred = meta_model.predict_proba(test_meta[meta_cols])[:, 1].astype(np.float32)
    return meta_model, meta_cols, test_pred
