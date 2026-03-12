from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RunConfig:
    data_dir: str = "."
    artifacts_root: str = "artifacts"
    registry_path: str = "artifacts/runs.sqlite"

    train_matches_name: str = "matches_df_train.csv"
    test_matches_name: str = "matches_df_test.csv"
    player_name: str = "player_df.csv"
    heroes_name: str = "Constants.Heroes.csv"
    adv_name: str = "dota_adv.csv"

    n_splits: int = 5
    random_state: int = 42
    model_name: str = "logreg"
    benchmark_model_name: str = "gpu_sgd"

    include_hero_roles: bool = False
    include_hero_meta: bool = True
    include_player_history: bool = True
    include_adv_features: bool = False
    include_role_flags: bool = False
    include_draft_relations: bool = False

    hero_encoding_mode: str = "auto"  # auto | signed | sides

    feature_profile: str = "auto"  # auto | xgb | logreg | custom
    include_game_mode_ohe: bool = False
    include_patch_date_features: bool = False

    include_hero_context: bool = False
    hero_context_prior: float = 20.0
    hero_context_n_mmr_buckets: int = 8

    cv_split_mode: str = "recent_windows"  # equal_dates | recent_windows
    cv_valid_window_days: int = 45
    cv_gap_days: int = 0
    cv_min_train_window_days: int = 90
    cv_selection_mode: str = (
        "recent_weighted"  # post_patch_mean | recent_weighted | last_fold
    )
    cv_recent_folds: int = 3
    cv_recent_decay: float = 0.7

    train_filter_mode: str = "all"  # all | post_patch
    train_weight_mode: str = "none"  # none | linear | exp
    train_recency_min_weight: float = 0.35
    train_recency_half_life_days: int = 60

    draft_relation_prior: float = 20.0
    draft_relation_recent_window_days: int = 45

    player_history_prior: float = 20.0
    hero_recent_window_days: int = 30

    patch_date: str = "2024-05-23"
    patch_transition_days: int = 30

    xgb_n_estimators: int = 1000
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.045625277317583535
    xgb_subsample: float = 0.6747726984328649
    xgb_colsample_bytree: float = 0.9121689611289032
    xgb_min_child_weight: float = 1.422574111230102
    xgb_reg_lambda: float = 0.9044662641617569
    xgb_tree_method: str = "hist"
    xgb_device: str = "cuda"
    xgb_reg_alpha: float = 0.0
    xgb_gamma: float = 0.0

    meta_C: float = 0.03906917997091556
    stack_base_models: List[str] = field(default_factory=lambda: ["logreg", "xgb"])

    lgb_n_estimators: int = 800
    lgb_learning_rate: float = 0.06524821211533363
    lgb_max_depth: int = 7
    lgb_num_leaves: int = 188
    lgb_subsample: float = 0.7457122281230221
    lgb_colsample_bytree: float = 0.6708755658644523
    lgb_min_child_samples: int = 21
    lgb_reg_lambda: float = 4.228516993743923
    lgb_n_jobs: int = -1

    logreg_C: float = 1.0
    logreg_max_iter: int = 1000
    logreg_tol: float = 1e-4
    logreg_solver: str = "qn"
    logreg_penalty: str = "elasticnet"
    logreg_l1_ratio: float = 0.5
    logreg_class_weight: str = "balanced"
    logreg_random_state: int = 42
    logreg_n_jobs: int = -1

    sgd_alpha: float = 1e-4
    sgd_max_iter: int = 1000
    sgd_loss: str = "log"

    target_col: str = "radiant_win"
    submission_col: str = "radiant_win"

    hero_numeric_cols: List[str] = field(
        default_factory=lambda: [
            "base_health",
            "base_mana",
            "base_armor",
            "base_attack_min",
            "base_attack_max",
            "base_str",
            "base_agi",
            "base_int",
            "str_gain",
            "agi_gain",
            "int_gain",
            "attack_range",
            "move_speed",
            "attack_rate",
        ]
    )

    hero_categorical_cols: List[str] = field(
        default_factory=lambda: ["primary_attr", "attack_type"]
    )

    @property
    def train_matches_path(self) -> Path:
        return Path(self.data_dir) / self.train_matches_name

    @property
    def test_matches_path(self) -> Path:
        return Path(self.data_dir) / self.test_matches_name

    @property
    def player_path(self) -> Path:
        return Path(self.data_dir) / self.player_name

    @property
    def heroes_path(self) -> Path:
        return Path(self.data_dir) / self.heroes_name

    @property
    def adv_path(self) -> Path:
        return Path(self.data_dir) / self.adv_name

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
