from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Dict, List, Tuple

import cudf
import numpy as np
import pandas as pd

from src.features_v2 import FeatureBuilderV2
from src.models import compute_binary_metrics, create_model, fit_model, predict_scores


def build_rolling_time_folds_equal_dates(
    matches_df: cudf.DataFrame,
    n_splits: int = 5,
) -> List[Dict]:
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")

    ordered = matches_df[["date"]].reset_index().to_pandas()
    ordered = ordered.sort_values(["date", "index"]).reset_index(drop=True)

    unique_dates = ordered["date"].drop_duplicates().reset_index(drop=True)
    n_dates = len(unique_dates)

    fold_size = n_dates // (n_splits + 1)
    if fold_size == 0:
        raise ValueError(
            f"Not enough unique dates ({n_dates}) for rolling CV with n_splits={n_splits}."
        )

    folds: List[Dict] = []

    for i in range(n_splits):
        train_end = fold_size * (i + 1)
        valid_end = fold_size * (i + 2) if i < n_splits - 1 else n_dates

        train_dates = unique_dates.iloc[:train_end]
        valid_dates = unique_dates.iloc[train_end:valid_end]

        train_idx = ordered.loc[ordered["date"].isin(train_dates), "index"].to_numpy()
        valid_idx = ordered.loc[ordered["date"].isin(valid_dates), "index"].to_numpy()

        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise RuntimeError(f"Empty fold generated at i={i}")

        if set(train_dates.astype(str)) & set(valid_dates.astype(str)):
            raise RuntimeError("Train and valid folds share the same dates")

        folds.append(
            {
                "fold": i,
                "train_idx": train_idx,
                "valid_idx": valid_idx,
            }
        )

    return folds


def build_recent_window_folds(
    matches_df: cudf.DataFrame,
    n_splits: int,
    valid_window_days: int,
    gap_days: int = 0,
    min_train_window_days: int = 90,
) -> List[Dict]:
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if valid_window_days < 1:
        raise ValueError("valid_window_days must be >= 1")

    ordered = matches_df[["date"]].reset_index().to_pandas()
    ordered = ordered.sort_values(["date", "index"]).reset_index(drop=True)

    if ordered.empty:
        raise ValueError("matches_df is empty")

    min_date = pd.Timestamp(ordered["date"].min()).normalize()
    max_date = pd.Timestamp(ordered["date"].max()).normalize()

    folds_rev: List[Dict] = []

    for rev in range(n_splits):
        valid_end = max_date - pd.Timedelta(days=rev * valid_window_days)
        valid_start = valid_end - pd.Timedelta(days=valid_window_days - 1)
        train_end = valid_start - pd.Timedelta(days=gap_days + 1)

        train_mask = ordered["date"] <= train_end
        valid_mask = (ordered["date"] >= valid_start) & (ordered["date"] <= valid_end)

        train_idx = ordered.loc[train_mask, "index"].to_numpy()
        valid_idx = ordered.loc[valid_mask, "index"].to_numpy()

        if len(valid_idx) == 0:
            raise RuntimeError(
                f"Empty validation fold for window [{valid_start.date()} .. {valid_end.date()}]. "
                f"Decrease n_splits or valid_window_days."
            )

        if len(train_idx) == 0:
            raise RuntimeError(
                f"Empty train fold before validation window [{valid_start.date()} .. {valid_end.date()}]. "
                f"Decrease n_splits or valid_window_days."
            )

        actual_train_min = pd.Timestamp(
            ordered.loc[train_mask, "date"].min()
        ).normalize()
        actual_train_span = (train_end - actual_train_min).days + 1
        if actual_train_span < min_train_window_days:
            raise RuntimeError(
                f"Train span too short ({actual_train_span} days) for fold with "
                f"valid_start={valid_start.date()}. "
                f"Need >= {min_train_window_days} days."
            )

        folds_rev.append(
            {
                "train_idx": train_idx,
                "valid_idx": valid_idx,
            }
        )

    folds = list(reversed(folds_rev))
    for i, fold in enumerate(folds):
        fold["fold"] = i

    if min_date >= max_date:
        raise RuntimeError("Not enough time variation to build recent-window folds")

    return folds


def build_time_folds(
    matches_df: cudf.DataFrame,
    cfg,
) -> List[Dict]:
    mode = getattr(cfg, "cv_split_mode", "recent_windows")

    if mode == "equal_dates":
        return build_rolling_time_folds_equal_dates(matches_df, n_splits=cfg.n_splits)

    if mode == "recent_windows":
        return build_recent_window_folds(
            matches_df=matches_df,
            n_splits=cfg.n_splits,
            valid_window_days=cfg.cv_valid_window_days,
            gap_days=cfg.cv_gap_days,
            min_train_window_days=cfg.cv_min_train_window_days,
        )

    raise ValueError(f"Unknown cv_split_mode={mode}")


def apply_training_policy(
    matches_df: cudf.DataFrame,
    cfg,
    reference_end_date=None,
) -> Tuple[cudf.DataFrame, np.ndarray | None]:
    if len(matches_df) == 0:
        return matches_df, None

    base_df = matches_df.reset_index(drop=True)
    pdf = base_df[["date"]].to_pandas().copy()
    pdf["date"] = pd.to_datetime(pdf["date"])

    keep_mask = np.ones(len(pdf), dtype=bool)

    filter_mode = getattr(cfg, "train_filter_mode", "all")
    if filter_mode == "post_patch":
        keep_mask &= (pdf["date"] >= pd.Timestamp(cfg.patch_date)).to_numpy()
    elif filter_mode != "all":
        raise ValueError(f"Unknown train_filter_mode={filter_mode}")

    kept_idx = np.flatnonzero(keep_mask).astype(np.int64)
    if len(kept_idx) == 0:
        raise RuntimeError(
            f"Training policy removed all rows. train_filter_mode={filter_mode}"
        )

    filtered = base_df.iloc[kept_idx].copy()

    weight_mode = getattr(cfg, "train_weight_mode", "none")
    if weight_mode == "none":
        return filtered, None

    selected_dates = pd.to_datetime(pdf.loc[keep_mask, "date"])

    ref_ts = (
        pd.Timestamp(reference_end_date)
        if reference_end_date is not None
        else pd.Timestamp(selected_dates.max())
    )

    age_days = (
        (ref_ts - selected_dates).dt.days.clip(lower=0).to_numpy(dtype=np.float32)
    )

    min_weight = float(getattr(cfg, "train_recency_min_weight", 0.35))

    if weight_mode == "linear":
        max_age = max(float(age_days.max()), 1.0)
        weights = 1.0 - (1.0 - min_weight) * (age_days / max_age)
    elif weight_mode == "exp":
        half_life = max(int(getattr(cfg, "train_recency_half_life_days", 60)), 1)
        decay = np.power(0.5, age_days / half_life).astype(np.float32)
        weights = min_weight + (1.0 - min_weight) * decay
    else:
        raise ValueError(f"Unknown train_weight_mode={weight_mode}")

    weights = weights.astype(np.float32)
    mean_w = float(weights.mean()) if len(weights) else 1.0
    if mean_w > 0:
        weights /= mean_w

    return filtered, weights


def _aggregate_metrics(folds: List[Dict]) -> Dict[str, float]:
    if not folds:
        return {
            "mean_gini": float("nan"),
            "std_gini": float("nan"),
            "mean_roc_auc": float("nan"),
            "std_roc_auc": float("nan"),
        }

    fold_gini = [m["gini"] for m in folds]
    fold_auc = [m["roc_auc"] for m in folds]
    return {
        "mean_gini": float(np.mean(fold_gini)),
        "std_gini": float(np.std(fold_gini)),
        "mean_roc_auc": float(np.mean(fold_auc)),
        "std_roc_auc": float(np.std(fold_auc)),
    }


def _select_metrics(
    fold_metrics: List[Dict],
    cfg,
) -> Dict[str, float]:
    if not fold_metrics:
        return {
            "selection_metric_name": "none",
            "selection_mean_gini": float("nan"),
            "selection_std_gini": float("nan"),
            "selection_mean_roc_auc": float("nan"),
            "selection_std_roc_auc": float("nan"),
        }

    ordered = sorted(
        fold_metrics,
        key=lambda m: (pd.Timestamp(m["valid_date_max"]), int(m["fold"])),
    )

    patch_ts = pd.Timestamp(cfg.patch_date)
    post_patch_folds = [
        m for m in ordered if pd.Timestamp(m["valid_date_min"]) >= patch_ts
    ]

    mode = getattr(cfg, "cv_selection_mode", "recent_weighted")

    if mode == "last_fold":
        chosen = [ordered[-1]]
        return {
            "selection_metric_name": "last_fold_gini",
            "selection_mean_gini": float(chosen[0]["gini"]),
            "selection_std_gini": 0.0,
            "selection_mean_roc_auc": float(chosen[0]["roc_auc"]),
            "selection_std_roc_auc": 0.0,
        }

    if mode == "recent_weighted":
        pool = post_patch_folds if post_patch_folds else ordered
        n_recent = max(1, min(int(getattr(cfg, "cv_recent_folds", 3)), len(pool)))
        chosen = pool[-n_recent:]

        decay = float(getattr(cfg, "cv_recent_decay", 0.7))
        weights = np.asarray(
            [decay ** (n_recent - 1 - i) for i in range(n_recent)],
            dtype=np.float64,
        )
        weights /= weights.sum()

        gini = np.asarray([m["gini"] for m in chosen], dtype=np.float64)
        auc = np.asarray([m["roc_auc"] for m in chosen], dtype=np.float64)

        return {
            "selection_metric_name": "recent_weighted_gini",
            "selection_mean_gini": float(np.sum(weights * gini)),
            "selection_std_gini": float(np.std(gini)),
            "selection_mean_roc_auc": float(np.sum(weights * auc)),
            "selection_std_roc_auc": float(np.std(auc)),
        }

    if mode == "post_patch_mean":
        pool = post_patch_folds if post_patch_folds else ordered
        agg = _aggregate_metrics(pool)
        return {
            "selection_metric_name": (
                "post_patch_mean_gini" if post_patch_folds else "mean_gini"
            ),
            "selection_mean_gini": agg["mean_gini"],
            "selection_std_gini": agg["std_gini"],
            "selection_mean_roc_auc": agg["mean_roc_auc"],
            "selection_std_roc_auc": agg["std_roc_auc"],
        }

    raise ValueError(f"Unknown cv_selection_mode={mode}")


def run_rolling_time_cv(
    matches_train: cudf.DataFrame,
    player_df: cudf.DataFrame,
    heroes_df: cudf.DataFrame,
    cfg,
    model_name: str,
) -> Dict:
    folds = build_time_folds(matches_train, cfg)
    oof_pred = np.full(len(matches_train), np.nan, dtype=np.float32)
    fold_metrics: List[Dict] = []

    last_feature_names = None
    last_feature_hash = None

    for fold in folds:
        train_idx = fold["train_idx"]
        valid_idx = fold["valid_idx"]

        fold_train_raw = matches_train.iloc[train_idx].reset_index(drop=True).copy()
        fold_valid = matches_train.iloc[valid_idx].reset_index(drop=True).copy()

        fold_train, sample_weight = apply_training_policy(
            fold_train_raw,
            cfg,
            reference_end_date=fold_train_raw["date"].max(),
        )

        builder_cfg = replace(cfg, model_name=model_name)
        builder = FeatureBuilderV2(builder_cfg)

        X_train, feature_names, feature_hash, train_match_ids = builder.fit_transform(
            fold_train,
            player_df,
            heroes_df,
        )
        X_valid, _, _, valid_match_ids = builder.transform(
            fold_valid,
            player_df,
            heroes_df,
        )

        train_left_ids = fold_train["match_id"].reset_index(drop=True).to_pandas()
        train_right_ids = train_match_ids.reset_index(drop=True).to_pandas()
        if not train_left_ids.equals(train_right_ids):
            raise RuntimeError("X_train row order mismatch after feature building")

        valid_left_ids = fold_valid["match_id"].reset_index(drop=True).to_pandas()
        valid_right_ids = valid_match_ids.reset_index(drop=True).to_pandas()
        if not valid_left_ids.equals(valid_right_ids):
            raise RuntimeError("X_valid row order mismatch after feature building")

        y_train = fold_train[cfg.target_col].astype("int32")
        y_valid = fold_valid[cfg.target_col].astype("int32")

        model = create_model(cfg, model_name=model_name)

        started = perf_counter()
        fit_model(model, X_train, y_train, sample_weight=sample_weight)
        train_time_sec = perf_counter() - started

        valid_score = predict_scores(model, X_valid)
        metrics = compute_binary_metrics(y_valid, valid_score)

        oof_pred[valid_idx] = np.asarray(
            valid_score.get() if hasattr(valid_score, "get") else valid_score,
            dtype=np.float32,
        )

        fold_metrics.append(
            {
                "fold": int(fold["fold"]),
                "model_name": model_name,
                "gini": float(metrics["gini"]),
                "roc_auc": float(metrics["roc_auc"]),
                "n_train_raw": int(len(fold_train_raw)),
                "n_train": int(len(fold_train)),
                "n_valid": int(len(fold_valid)),
                "train_date_min": str(fold_train["date"].min()),
                "train_date_max": str(fold_train["date"].max()),
                "valid_date_min": str(fold_valid["date"].min()),
                "valid_date_max": str(fold_valid["date"].max()),
                "train_time_sec": float(train_time_sec),
                "n_features": int(X_train.shape[1]),
                "matrix_shape_train": [int(X_train.shape[0]), int(X_train.shape[1])],
                "matrix_shape_valid": [int(X_valid.shape[0]), int(X_valid.shape[1])],
                "train_filter_mode": getattr(cfg, "train_filter_mode", "all"),
                "train_weight_mode": getattr(cfg, "train_weight_mode", "none"),
                "sample_weight_min": (
                    float(np.min(sample_weight)) if sample_weight is not None else 1.0
                ),
                "sample_weight_max": (
                    float(np.max(sample_weight)) if sample_weight is not None else 1.0
                ),
            }
        )

        last_feature_names = feature_names
        last_feature_hash = feature_hash

    overall = _aggregate_metrics(fold_metrics)

    patch_ts = pd.Timestamp(cfg.patch_date)
    post_patch_folds = [
        m for m in fold_metrics if pd.Timestamp(m["valid_date_min"]) >= patch_ts
    ]
    post_patch = _aggregate_metrics(post_patch_folds)

    selection = _select_metrics(fold_metrics, cfg)

    oof_df = cudf.DataFrame(
        {
            "match_id": matches_train["match_id"],
            "oof_pred": oof_pred,
        }
    )

    return {
        "folds": fold_metrics,
        "mean_gini": overall["mean_gini"],
        "std_gini": overall["std_gini"],
        "mean_roc_auc": overall["mean_roc_auc"],
        "std_roc_auc": overall["std_roc_auc"],
        "post_patch_n_folds": int(len(post_patch_folds)),
        "post_patch_mean_gini": post_patch["mean_gini"],
        "post_patch_std_gini": post_patch["std_gini"],
        "post_patch_mean_roc_auc": post_patch["mean_roc_auc"],
        "post_patch_std_roc_auc": post_patch["std_roc_auc"],
        "selection_metric_name": selection["selection_metric_name"],
        "selection_mean_gini": float(selection["selection_mean_gini"]),
        "selection_std_gini": float(selection["selection_std_gini"]),
        "selection_mean_roc_auc": float(selection["selection_mean_roc_auc"]),
        "selection_std_roc_auc": float(selection["selection_std_roc_auc"]),
        "oof": oof_df,
        "feature_names": last_feature_names,
        "feature_hash": last_feature_hash,
    }
