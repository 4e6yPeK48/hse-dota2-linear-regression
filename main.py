import argparse
from datetime import datetime, timezone
import cudf
import numpy as np

from src.artifacts import save_run_artifacts
from src.config import RunConfig
from src.features_v2 import (
    FeatureBuilderV2,
    clean_player_df_prematch_fields,
)
from src.hashers import hash_config
from src.io import load_datasets
from src.registry import fetch_runs, init_registry, log_run
from src.models import create_model, fit_model, predict_proba_binary
from src.validation import apply_training_policy, run_rolling_time_cv
from src.stacking import (
    build_base_oof_and_test_preds,
    fit_final_stack_and_predict,
    run_stacking_cv,
)


def make_run_id(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"


def prepare_data(cfg: RunConfig):
    train_matches, test_matches, player_df, heroes_df = load_datasets(cfg)

    all_match_ids = cudf.concat(
        [train_matches["match_id"], test_matches["match_id"]],
        ignore_index=True,
    ).drop_duplicates()

    player_clean, clean_stats = clean_player_df_prematch_fields(
        player_df,
        all_match_ids,
        heroes_df,
    )

    return train_matches, test_matches, player_clean, heroes_df, clean_stats


def train_once(cfg: RunConfig):
    init_registry(cfg.registry_path)

    train_matches, test_matches, player_df, heroes_df, clean_stats = prepare_data(cfg)

    cv_result = run_rolling_time_cv(
        matches_train=train_matches,
        player_df=player_df,
        heroes_df=heroes_df,
        cfg=cfg,
        model_name=cfg.model_name,
    )

    train_for_fit, sample_weight = apply_training_policy(
        train_matches,
        cfg,
        reference_end_date=train_matches["date"].max(),
    )

    builder = FeatureBuilderV2(cfg)
    X_train, feature_names, feature_hash, _ = builder.fit_transform(
        train_for_fit,
        player_df,
        heroes_df,
    )
    X_test, _, _, _ = builder.transform(
        test_matches,
        player_df,
        heroes_df,
    )

    y_train = train_for_fit[cfg.target_col].astype("int32")
    model = create_model(cfg, cfg.model_name)
    fit_model(model, X_train, y_train, sample_weight=sample_weight)

    test_pred = predict_proba_binary(model, X_test)

    test_pred_df = cudf.DataFrame(
        {
            "match_id": test_matches["match_id"],
            "prediction": test_pred,
        }
    )
    submission_df = cudf.DataFrame(
        {
            "match_id": test_matches["match_id"],
            cfg.submission_col: test_pred,
        }
    )

    run_id = make_run_id(cfg.model_name)
    config_hash = hash_config(cfg)

    metrics = {
        "clean_stats": clean_stats,
        "cv": {
            "folds": cv_result["folds"],
            "mean_gini": cv_result["mean_gini"],
            "std_gini": cv_result["std_gini"],
            "mean_roc_auc": cv_result["mean_roc_auc"],
            "std_roc_auc": cv_result["std_roc_auc"],
            "post_patch_n_folds": cv_result["post_patch_n_folds"],
            "post_patch_mean_gini": cv_result["post_patch_mean_gini"],
            "post_patch_std_gini": cv_result["post_patch_std_gini"],
            "post_patch_mean_roc_auc": cv_result["post_patch_mean_roc_auc"],
            "post_patch_std_roc_auc": cv_result["post_patch_std_roc_auc"],
            "selection_metric_name": cv_result["selection_metric_name"],
            "selection_mean_gini": cv_result["selection_mean_gini"],
            "selection_std_gini": cv_result["selection_std_gini"],
            "selection_mean_roc_auc": cv_result["selection_mean_roc_auc"],
            "selection_std_roc_auc": cv_result["selection_std_roc_auc"],
        },
        "feature_hash": feature_hash,
        "feature_groups": builder.get_feature_groups(),
        "train_policy": {
            "train_filter_mode": cfg.train_filter_mode,
            "train_weight_mode": cfg.train_weight_mode,
            "train_recency_min_weight": cfg.train_recency_min_weight,
            "train_recency_half_life_days": cfg.train_recency_half_life_days,
            "n_final_train_rows": int(len(train_for_fit)),
        },
    }

    model_bundle = {
        "model": model,
        "feature_builder": builder,
        "config": cfg.to_dict(),
    }

    artifacts_dir = save_run_artifacts(
        artifacts_root=cfg.artifacts_root,
        run_id=run_id,
        config=cfg.to_dict(),
        metrics=metrics,
        oof_df=cv_result["oof"],
        test_pred_df=test_pred_df,
        submission_df=submission_df,
        model_bundle=model_bundle,
        feature_names=feature_names,
    )

    log_run(
        cfg.registry_path,
        {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_hash": config_hash,
            "model_name": cfg.model_name,
            "feature_groups": builder.get_feature_groups(),
            "feature_hash": feature_hash,
            "metrics": metrics,
            "mean_gini": cv_result["selection_mean_gini"],
            "std_gini": cv_result["selection_std_gini"],
            "mean_roc_auc": cv_result["selection_mean_roc_auc"],
            "std_roc_auc": cv_result["selection_std_roc_auc"],
            "artifacts_dir": artifacts_dir,
        },
    )

    print(
        {
            "run_id": run_id,
            "artifacts_dir": artifacts_dir,
            "selection_metric_name": cv_result["selection_metric_name"],
            "selection_mean_gini": cv_result["selection_mean_gini"],
            "post_patch_mean_gini": cv_result["post_patch_mean_gini"],
            "global_mean_gini": cv_result["mean_gini"],
        }
    )


def train_stack(cfg: RunConfig, base_model_names: list[str]):
    init_registry(cfg.registry_path)

    train_matches, test_matches, player_df, heroes_df, clean_stats = prepare_data(cfg)

    base_result = build_base_oof_and_test_preds(
        train_matches=train_matches,
        test_matches=test_matches,
        player_df=player_df,
        heroes_df=heroes_df,
        cfg=cfg,
        base_model_names=base_model_names,
    )

    stack_cv = run_stacking_cv(
        train_matches=train_matches,
        oof_pdf=base_result["oof_pdf"],
        cfg=cfg,
        base_model_names=base_model_names,
    )

    meta_model, meta_cols, test_pred = fit_final_stack_and_predict(
        train_matches=train_matches,
        test_matches=test_matches,
        oof_pdf=base_result["oof_pdf"],
        test_pdf=base_result["test_pdf"],
        cfg=cfg,
        base_model_names=base_model_names,
    )

    test_pred_df = cudf.DataFrame(
        {
            "match_id": test_matches["match_id"],
            "prediction": test_pred,
        }
    )
    submission_df = cudf.DataFrame(
        {
            "match_id": test_matches["match_id"],
            cfg.submission_col: test_pred,
        }
    )

    run_id = make_run_id("stack")
    config_hash = hash_config(cfg)

    metrics = {
        "clean_stats": clean_stats,
        "cv": {
            "folds": stack_cv["folds"],
            "mean_gini": stack_cv["mean_gini"],
            "std_gini": stack_cv["std_gini"],
            "mean_roc_auc": stack_cv["mean_roc_auc"],
            "std_roc_auc": stack_cv["std_roc_auc"],
            "post_patch_n_folds": stack_cv["post_patch_n_folds"],
            "post_patch_mean_gini": stack_cv["post_patch_mean_gini"],
            "post_patch_std_gini": stack_cv["post_patch_std_gini"],
            "post_patch_mean_roc_auc": stack_cv["post_patch_mean_roc_auc"],
            "post_patch_std_roc_auc": stack_cv["post_patch_std_roc_auc"],
            "selection_metric_name": stack_cv["selection_metric_name"],
            "selection_mean_gini": stack_cv["selection_mean_gini"],
            "selection_std_gini": stack_cv["selection_std_gini"],
            "selection_mean_roc_auc": stack_cv["selection_mean_roc_auc"],
            "selection_std_roc_auc": stack_cv["selection_std_roc_auc"],
        },
        "base_models": {
            name: {
                "selection_mean_gini": base_result["base_cv"][name]["selection_mean_gini"],
                "post_patch_mean_gini": base_result["base_cv"][name]["post_patch_mean_gini"],
                "global_mean_gini": base_result["base_cv"][name]["mean_gini"],
            }
            for name in base_model_names
        },
        "meta_feature_names": meta_cols,
        "feature_groups": ["stacking"],
    }

    model_bundle = {
        "stacking": True,
        "base_models": base_result["base_bundles"],
        "meta_model": meta_model,
        "meta_feature_names": meta_cols,
        "base_model_names": base_model_names,
        "config": cfg.to_dict(),
    }

    artifacts_dir = save_run_artifacts(
        artifacts_root=cfg.artifacts_root,
        run_id=run_id,
        config=cfg.to_dict(),
        metrics=metrics,
        oof_df=stack_cv["oof"],
        test_pred_df=test_pred_df,
        submission_df=submission_df,
        model_bundle=model_bundle,
        feature_names=meta_cols,
    )

    log_run(
        cfg.registry_path,
        {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_hash": config_hash,
            "model_name": "stack",
            "feature_groups": ["stacking"],
            "feature_hash": "stack_meta",
            "metrics": metrics,
            "mean_gini": stack_cv["selection_mean_gini"],
            "std_gini": stack_cv["selection_std_gini"],
            "mean_roc_auc": stack_cv["selection_mean_roc_auc"],
            "std_roc_auc": stack_cv["selection_std_roc_auc"],
            "artifacts_dir": artifacts_dir,
        },
    )

    print(
        {
            "run_id": run_id,
            "artifacts_dir": artifacts_dir,
            "base_model_names": base_model_names,
            "selection_metric_name": stack_cv["selection_metric_name"],
            "selection_mean_gini": stack_cv["selection_mean_gini"],
            "post_patch_mean_gini": stack_cv["post_patch_mean_gini"],
            "global_mean_gini": stack_cv["mean_gini"],
        }
    )


def benchmark(cfg: RunConfig):
    init_registry(cfg.registry_path)

    train_matches, _, player_df, heroes_df, _ = prepare_data(cfg)

    for model_name in [cfg.model_name, cfg.benchmark_model_name]:
        result = run_rolling_time_cv(
            matches_train=train_matches,
            player_df=player_df,
            heroes_df=heroes_df,
            cfg=cfg,
            model_name=model_name,
        )
        print(
            {
                "model_name": model_name,
                "selection_metric_name": result["selection_metric_name"],
                "selection_mean_gini": result["selection_mean_gini"],
                "post_patch_mean_gini": result["post_patch_mean_gini"],
                "global_mean_gini": result["mean_gini"],
                "post_patch_mean_roc_auc": result["post_patch_mean_roc_auc"],
                "global_mean_roc_auc": result["mean_roc_auc"],
                "std_gini": result["std_gini"],
            }
        )



def infer(cfg: RunConfig, model_path: str):
    import pickle
    import pandas as pd

    _, test_matches, player_df, heroes_df, _ = prepare_data(cfg)

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    if bundle.get("stacking", False):
        base_rows = []
        for item in bundle["base_models"]:
            model_name = item["model_name"]
            model = item["model"]
            builder = item["feature_builder"]

            X_test, _, _, _ = builder.transform(
                test_matches,
                player_df,
                heroes_df,
            )
            pred = predict_proba_binary(model, X_test)
            base_rows.append((model_name, pred))

        meta_df = test_matches[["match_id", "date", "avg_mmr"]].to_pandas().copy()
        meta_df["date"] = pd.to_datetime(meta_df["date"])
        patch_date = pd.Timestamp(cfg.patch_date)
        delta = (meta_df["date"] - patch_date).dt.days.fillna(0).astype(np.int32)
        meta_df["meta_is_post_patch"] = (meta_df["date"] >= patch_date).astype(np.int8)
        meta_df["meta_days_since_patch"] = np.maximum(delta, 0).astype(np.int32)
        meta_df["meta_avg_mmr"] = pd.to_numeric(meta_df["avg_mmr"], errors="coerce").fillna(
            meta_df["avg_mmr"].median() if meta_df["avg_mmr"].notna().any() else 0.0
        ).astype(np.float32)

        for model_name, pred in base_rows:
            meta_df[f"pred__{model_name}"] = pred

        meta_model = bundle["meta_model"]
        meta_cols = bundle["meta_feature_names"]
        test_pred = meta_model.predict_proba(meta_df[meta_cols])[:, 1].astype(np.float32)
    else:
        model = bundle["model"]
        builder = bundle["feature_builder"]

        X_test, _, _, _ = builder.transform(
            test_matches,
            player_df,
            heroes_df,
        )
        test_pred = predict_proba_binary(model, X_test)

    submission_df = cudf.DataFrame(
        {
            "match_id": test_matches["match_id"],
            cfg.submission_col: test_pred,
        }
    )
    print(submission_df.head().to_pandas())


def show_runs(cfg: RunConfig, limit: int):
    init_registry(cfg.registry_path)
    df = fetch_runs(cfg.registry_path, limit=limit)
    print(df)


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=".")
    common.add_argument("--artifacts-root", default="artifacts")
    common.add_argument("--registry-path", default="artifacts/runs.sqlite")

    common.add_argument("--n-splits", type=int, default=5)

    common.add_argument("--model-name", default="logreg")
    common.add_argument("--benchmark-model-name", default="logreg")

    common.add_argument("--include-hero-meta", action="store_true")
    common.add_argument("--disable-hero-meta", action="store_true")

    common.add_argument("--include-hero-roles", action="store_true")
    common.add_argument("--disable-hero-roles", action="store_true")

    common.add_argument("--disable-player-history", action="store_true")
    common.add_argument("--disable-adv-features", action="store_true")
    common.add_argument("--include-draft-relations", action="store_true")
    common.add_argument("--include-role-flags", action="store_true")

    common.add_argument(
        "--feature-profile",
        choices=["auto", "xgb", "logreg", "custom"],
        default="auto",
    )
    common.add_argument("--include-game-mode-ohe", action="store_true")
    common.add_argument("--include-patch-date-features", action="store_true")

    common.add_argument("--include-hero-context", action="store_true")
    common.add_argument("--hero-context-prior", type=float, default=20.0)
    common.add_argument("--hero-context-n-mmr-buckets", type=int, default=8)

    common.add_argument(
        "--cv-split-mode",
        choices=["equal_dates", "recent_windows"],
        default="recent_windows",
    )
    common.add_argument("--cv-valid-window-days", type=int, default=45)
    common.add_argument("--cv-gap-days", type=int, default=0)
    common.add_argument("--cv-min-train-window-days", type=int, default=90)
    common.add_argument(
        "--cv-selection-mode",
        choices=["post_patch_mean", "recent_weighted", "last_fold"],
        default="recent_weighted",
    )
    common.add_argument("--cv-recent-folds", type=int, default=3)
    common.add_argument("--cv-recent-decay", type=float, default=0.7)

    common.add_argument(
        "--train-filter-mode",
        choices=["all", "post_patch"],
        default="all",
    )
    common.add_argument(
        "--train-weight-mode",
        choices=["none", "linear", "exp"],
        default="none",
    )
    common.add_argument("--train-recency-min-weight", type=float, default=0.35)
    common.add_argument("--train-recency-half-life-days", type=int, default=60)

    common.add_argument("--logreg-C", type=float, default=1.0)
    common.add_argument("--logreg-max-iter", type=int, default=1000)

    common.add_argument("--sgd-alpha", type=float, default=1e-4)
    common.add_argument("--sgd-max-iter", type=int, default=1000)
    common.add_argument("--sgd-loss", default="log")

    common.add_argument("--xgb-reg-alpha", type=float, default=0.0)
    common.add_argument("--xgb-gamma", type=float, default=0.0)

    subparsers.add_parser("train", parents=[common])
    subparsers.add_parser("benchmark", parents=[common])

    infer_parser = subparsers.add_parser("infer", parents=[common])
    infer_parser.add_argument("--model-path", required=True)

    runs_parser = subparsers.add_parser("show-runs", parents=[common])
    runs_parser.add_argument("--limit", type=int, default=20)

    return parser.parse_args()


def build_config(args) -> RunConfig:
    include_hero_meta = True
    if getattr(args, "disable_hero_meta", False):
        include_hero_meta = False
    elif getattr(args, "include_hero_meta", False):
        include_hero_meta = True

    include_hero_roles = False
    if getattr(args, "disable_hero_roles", False):
        include_hero_roles = False
    elif getattr(args, "include_hero_roles", False):
        include_hero_roles = True

    include_player_history = not getattr(args, "disable_player_history", False)
    include_adv_features = not getattr(args, "disable_adv_features", False)

    return RunConfig(
        data_dir=args.data_dir,
        artifacts_root=args.artifacts_root,
        registry_path=args.registry_path,
        n_splits=args.n_splits,
        random_state=42,
        model_name=args.model_name,
        benchmark_model_name=args.benchmark_model_name,

        include_hero_meta=include_hero_meta,
        include_hero_roles=include_hero_roles,
        include_player_history=include_player_history,
        include_adv_features=include_adv_features,
        include_draft_relations=getattr(args, "include_draft_relations", False),
        include_role_flags=getattr(args, "include_role_flags", False),

        feature_profile=args.feature_profile,
        include_game_mode_ohe=args.include_game_mode_ohe,
        include_patch_date_features=args.include_patch_date_features,

        include_hero_context=args.include_hero_context,
        hero_context_prior=args.hero_context_prior,
        hero_context_n_mmr_buckets=args.hero_context_n_mmr_buckets,

        cv_split_mode=args.cv_split_mode,
        cv_valid_window_days=args.cv_valid_window_days,
        cv_gap_days=args.cv_gap_days,
        cv_min_train_window_days=args.cv_min_train_window_days,
        cv_selection_mode=args.cv_selection_mode,
        cv_recent_folds=args.cv_recent_folds,
        cv_recent_decay=args.cv_recent_decay,

        train_filter_mode=args.train_filter_mode,
        train_weight_mode=args.train_weight_mode,
        train_recency_min_weight=args.train_recency_min_weight,
        train_recency_half_life_days=args.train_recency_half_life_days,

        logreg_C=args.logreg_C,
        logreg_max_iter=args.logreg_max_iter,

        sgd_alpha=args.sgd_alpha,
        sgd_max_iter=args.sgd_max_iter,
        sgd_loss=args.sgd_loss,

        xgb_reg_alpha=args.xgb_reg_alpha,
        xgb_gamma=args.xgb_gamma,
    )




if __name__ == "__main__":
    args = parse_args()
    cfg = build_config(args)

    if args.command == "train":
        train_once(cfg)
    elif args.command == "benchmark":
        benchmark(cfg)
    elif args.command == "infer":
        infer(cfg, args.model_path)
    elif args.command == "show-runs":
        show_runs(cfg, args.limit)
    elif args.command == "train-stack":
        base_model_names = [x.strip() for x in args.base_models.split(",") if x.strip()]
        train_stack(cfg, base_model_names)
