import argparse
import json
from dataclasses import replace
from pathlib import Path

import cudf
import optuna

from src.config import RunConfig
from src.features_v2 import clean_player_df_prematch_fields
from src.io import load_datasets
from src.validation import run_rolling_time_cv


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

    return train_matches, player_clean, heroes_df, clean_stats


def suggest_lgbm_params(trial: optuna.Trial, cfg: RunConfig) -> RunConfig:
    max_depth = trial.suggest_int("lgb_max_depth", 4, 10)
    max_num_leaves = min(255, 2**max_depth)

    return replace(
        cfg,
        model_name="lgbm",
        lgb_n_estimators=trial.suggest_int("lgb_n_estimators", 300, 1400, step=100),
        lgb_learning_rate=trial.suggest_float(
            "lgb_learning_rate", 0.02, 0.12, log=True
        ),
        lgb_max_depth=max_depth,
        lgb_num_leaves=trial.suggest_int("lgb_num_leaves", 31, max_num_leaves),
        lgb_subsample=trial.suggest_float("lgb_subsample", 0.6, 0.95),
        lgb_colsample_bytree=trial.suggest_float("lgb_colsample_bytree", 0.5, 0.95),
        lgb_min_child_samples=trial.suggest_int("lgb_min_child_samples", 10, 80),
        lgb_reg_lambda=trial.suggest_float("lgb_reg_lambda", 1e-3, 10.0, log=True),
    )


def suggest_xgb_params(trial: optuna.Trial, cfg: RunConfig) -> RunConfig:
    return replace(
        cfg,
        model_name="xgb",
        xgb_n_estimators=trial.suggest_int("xgb_n_estimators", 300, 900, step=100),
        xgb_max_depth=trial.suggest_int("xgb_max_depth", 3, 5),
        xgb_learning_rate=trial.suggest_float(
            "xgb_learning_rate", 0.03, 0.12, log=True
        ),
        xgb_subsample=trial.suggest_float("xgb_subsample", 0.65, 0.9),
        xgb_colsample_bytree=trial.suggest_float("xgb_colsample_bytree", 0.5, 0.8),
        xgb_min_child_weight=trial.suggest_float("xgb_min_child_weight", 3.0, 12.0),
        xgb_reg_lambda=trial.suggest_float("xgb_reg_lambda", 1e-2, 20.0, log=True),
        xgb_reg_alpha=trial.suggest_float("xgb_reg_alpha", 1e-3, 10.0, log=True),
        xgb_gamma=trial.suggest_float("xgb_gamma", 1e-3, 5.0, log=True),
    )


def suggest_logreg_params(trial: optuna.Trial, cfg: RunConfig) -> RunConfig:
    return replace(
        cfg,
        model_name="logreg",
        logreg_C=trial.suggest_float("logreg_C", 1e-4, 100.0, log=True),
        # logreg_max_iter=trial.suggest_int("logreg_max_iter", 1000, 2000, step=100),
        # logreg_tol=trial.suggest_float("logreg_tol", 1e-6, 1e-4, log=True),
        logreg_penalty=trial.suggest_categorical("logreg_penalty", ["l1", "l2", "elasticnet"]),
        logreg_l1_ratio=trial.suggest_float("logreg_l1_ratio", 0.0, 1.0),
        # logreg_random_state=trial.suggest_int("logreg_random_state", 0, 1000),
    )


def build_base_config(args) -> RunConfig:
    return RunConfig(
        data_dir=args.data_dir,
        artifacts_root=args.artifacts_root,
        registry_path=args.registry_path,
        n_splits=args.n_splits,
        model_name=args.model_name,
        benchmark_model_name="logreg",
        include_hero_meta=not args.disable_hero_meta,
        include_hero_roles=args.include_hero_roles,
        include_player_history=not args.disable_player_history,
        include_adv_features=False,
        random_state=args.random_state,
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
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", choices=["lgbm", "xgb"], required=True)
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--registry-path", default="artifacts/runs.sqlite")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)

    parser.add_argument("--disable-hero-meta", action="store_true")
    parser.add_argument("--include-hero-roles", action="store_true")
    parser.add_argument("--disable-player-history", action="store_true")

    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--study-path", default="artifacts/optuna_study.sqlite3")
    parser.add_argument("--timeout-sec", type=int, default=None)

    args = parser.parse_args()

    base_cfg = build_base_config(args)
    train_matches, player_df, heroes_df, clean_stats = prepare_data(base_cfg)

    study_name = args.study_name or f"{args.model_name}_post_patch_cv"
    storage = f"sqlite:///{Path(args.study_path).as_posix()}"

    def objective(trial: optuna.Trial) -> float:
        if args.model_name == "lgbm":
            cfg = suggest_lgbm_params(trial, base_cfg)
        elif args.model_name == "xgb":
            cfg = suggest_xgb_params(trial, base_cfg)
        else:
            cfg = suggest_logreg_params(trial, base_cfg)

        result = run_rolling_time_cv(
            matches_train=train_matches,
            player_df=player_df,
            heroes_df=heroes_df,
            cfg=cfg,
            model_name=cfg.model_name,
        )

        trial.set_user_attr("selection_metric_name", result["selection_metric_name"])
        trial.set_user_attr("selection_mean_gini", result["selection_mean_gini"])
        trial.set_user_attr("post_patch_mean_gini", result["post_patch_mean_gini"])
        trial.set_user_attr("global_mean_gini", result["mean_gini"])
        trial.set_user_attr("clean_stats", clean_stats)

        return float(result["selection_mean_gini"])

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout_sec)

    best_payload = {
        "study_name": study.study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial_number": study.best_trial.number,
        "best_trial_user_attrs": study.best_trial.user_attrs,
    }

    print(json.dumps(best_payload, ensure_ascii=False, indent=2))

    best_path = Path(args.study_path).with_suffix(f".{args.model_name}.best.json")
    best_path.write_text(
        json.dumps(best_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
