from __future__ import annotations

from typing import Dict, List, Tuple
import cudf
import pandas as pd

from src.hero_context import HeroContextEncoder
from src.config import RunConfig
from src.features import FeatureBuilderV1, clean_player_picks
from src.hashers import hash_feature_names
from src.player_history import PlayerHistoryEncoder
from src.draft_relations import DraftRelationEncoder


def clean_player_df_prematch_fields(
    player_df: cudf.DataFrame,
    match_ids: cudf.Series,
    heroes_df: cudf.DataFrame,
) -> Tuple[cudf.DataFrame, Dict[str, int]]:
    clean_picks, stats = clean_player_picks(player_df, match_ids, heroes_df)
    valid_match_ids = clean_picks["match_id"].drop_duplicates()

    valid_slots = (
        (player_df["player_slot"] >= 0) & (player_df["player_slot"] <= 4)
    ) | ((player_df["player_slot"] >= 128) & (player_df["player_slot"] <= 132))

    keep_cols = ["match_id", "player_slot", "account_id", "hero_id"]
    keep_cols = [c for c in keep_cols if c in player_df.columns]

    player_clean = player_df.loc[
        player_df["match_id"].isin(valid_match_ids) & valid_slots,
        keep_cols,
    ].copy()

    player_clean = player_clean.sort_values(["match_id", "player_slot"]).reset_index(
        drop=True
    )
    return player_clean, stats


class FeatureBuilderV2(FeatureBuilderV1):
    def __init__(self, cfg: RunConfig):
        super().__init__(cfg)
        self.player_history_encoder_: PlayerHistoryEncoder | None = None
        self.draft_relation_encoder_: DraftRelationEncoder | None = None
        self.hero_context_encoder_: HeroContextEncoder | None = None

    def _resolved_feature_profile(self) -> str:
        profile = getattr(self.cfg, "feature_profile", "auto")
        if profile == "auto":
            if getattr(self.cfg, "model_name", "xgb") == "logreg":
                return "logreg"
            return "xgb"
        return profile

    def _use_lite_profile(self) -> bool:
        return self._resolved_feature_profile() in {"xgb", "logreg"}

    def _should_include_patch_date_features(self) -> bool:
        return bool(getattr(self.cfg, "include_patch_date_features", False))

    def _should_include_game_mode_ohe(self) -> bool:
        if self._resolved_feature_profile() == "custom":
            return True
        return bool(getattr(self.cfg, "include_game_mode_ohe", False))

    def _should_include_hero_meta(self) -> bool:
        if self._resolved_feature_profile() == "custom":
            return bool(self.cfg.include_hero_meta)
        return False

    def _should_include_player_history(self) -> bool:
        if self._resolved_feature_profile() == "custom":
            return bool(getattr(self.cfg, "include_player_history", True))
        return False

    def _should_include_draft_relations(self) -> bool:
        if self._resolved_feature_profile() == "custom":
            return bool(getattr(self.cfg, "include_draft_relations", False))
        return False

    def _should_include_hero_context(self) -> bool:
        return bool(getattr(self.cfg, "include_hero_context", False))

    def _fit_base_metadata(
        self,
        train_matches: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ) -> None:
        self.avg_mmr_fill_value_ = (
            float(train_matches["avg_mmr"].dropna().median())
            if train_matches["avg_mmr"].notna().any()
            else 0.0
        )

        region_series = train_matches["region"].fillna("__MISSING__").astype("str")
        self.region_categories_ = sorted(region_series.unique().to_pandas().tolist())

        self.game_mode_categories_ = sorted(
            train_matches["game_mode"]
            .dropna()
            .astype("int32")
            .unique()
            .to_pandas()
            .tolist()
        )

        self.hero_ids_ = sorted(
            heroes_df["id"].dropna().astype("int32").unique().to_pandas().tolist()
        )

        self.primary_attr_categories_ = sorted(
            heroes_df["primary_attr"]
            .fillna("__MISSING__")
            .astype("str")
            .unique()
            .to_pandas()
            .tolist()
        )

        self.attack_type_categories_ = sorted(
            heroes_df["attack_type"]
            .fillna("__MISSING__")
            .astype("str")
            .unique()
            .to_pandas()
            .tolist()
        )

        self.role_categories_ = self._extract_role_categories(heroes_df)

    def _build_date_features(self, matches_df: cudf.DataFrame) -> cudf.DataFrame:
        if not self._use_lite_profile():
            return super()._build_date_features(matches_df)

        out = cudf.DataFrame()
        month = matches_df["date"].dt.month.fillna(0).astype("int8")
        weekday = matches_df["date"].dt.weekday.fillna(0).astype("int8")

        for m in range(1, 13):
            out[f"month__{m}"] = month.eq(m).astype("int8")

        for d in range(7):
            out[f"weekday__{d}"] = weekday.eq(d).astype("int8")

        if self._should_include_patch_date_features():
            patch_date = pd.Timestamp(self.cfg.patch_date)
            delta_days = (
                (matches_df["date"] - patch_date).dt.days.fillna(0).astype("int32")
            )
            out["is_post_patch"] = (matches_df["date"] >= patch_date).astype("int8")
            out["days_since_patch"] = delta_days.clip(lower=0).astype("int16")

        return out

    def _build_match_features(self, matches_df: cudf.DataFrame) -> cudf.DataFrame:
        out = cudf.DataFrame()

        avg_mmr = matches_df["avg_mmr"].astype("float32")
        out["avg_mmr_missing"] = avg_mmr.isna().astype("int8")
        out["avg_mmr"] = avg_mmr.fillna(self.avg_mmr_fill_value_).astype("float32")

        region = matches_df["region"].fillna("__MISSING__").astype("str")
        for cat in self.region_categories_:
            out[f"region__{cat}"] = region.eq(cat).astype("int8")

        if self._should_include_game_mode_ohe():
            game_mode = matches_df["game_mode"].fillna(-1).astype("int32")
            for cat in self.game_mode_categories_:
                out[f"game_mode__{cat}"] = game_mode.eq(cat).astype("int8")

        return out

    def fit(
        self,
        train_matches: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ):
        self.fit_transform(train_matches, player_df, heroes_df)
        return self

    def fit_transform(
        self,
        train_matches: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ):
        self._fit_base_metadata(train_matches, heroes_df)

        history_train = None
        draft_rel_train = None
        hero_ctx_train = None

        if self._should_include_draft_relations():
            self.draft_relation_encoder_ = DraftRelationEncoder(
                prior_strength=self.cfg.draft_relation_prior,
                recent_window_days=self.cfg.draft_relation_recent_window_days,
                patch_date=self.cfg.patch_date,
            )
            draft_rel_train = self.draft_relation_encoder_.fit_transform(
                train_matches,
                player_df,
            )

        if self._should_include_player_history():
            self.player_history_encoder_ = PlayerHistoryEncoder(
                prior_strength=self.cfg.player_history_prior,
                recent_window_days=self.cfg.hero_recent_window_days,
                patch_date=self.cfg.patch_date,
            )
            history_train = self.player_history_encoder_.fit_transform(
                train_matches,
                player_df,
            )

        if self._should_include_hero_context():
            self.hero_context_encoder_ = HeroContextEncoder(
                prior_strength=self.cfg.hero_context_prior,
                n_mmr_buckets=self.cfg.hero_context_n_mmr_buckets,
                patch_date=self.cfg.patch_date,
            )
            hero_ctx_train = self.hero_context_encoder_.fit_transform(
                train_matches,
                player_df,
            )

        X, feature_names, feature_hash, match_ids = self._transform_core(
            matches_df=train_matches,
            player_df=player_df,
            heroes_df=heroes_df,
            player_history_features=history_train,
            draft_relation_features=draft_rel_train,
            hero_context_features=hero_ctx_train,
        )
        self.feature_names_ = feature_names
        self.feature_hash_ = feature_hash
        return X, feature_names, feature_hash, match_ids

    def transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ):
        history_features = None
        draft_relation_features = None
        hero_context_features = None

        if self._should_include_draft_relations():
            if self.draft_relation_encoder_ is None:
                raise RuntimeError(
                    "FeatureBuilderV2 must be fitted before transform()."
                )
            draft_relation_features = self.draft_relation_encoder_.transform(
                matches_df,
                player_df,
            )

        if self._should_include_player_history():
            if self.player_history_encoder_ is None:
                raise RuntimeError(
                    "FeatureBuilderV2 must be fitted before transform()."
                )
            history_features = self.player_history_encoder_.transform(
                matches_df,
                player_df,
            )

        if self._should_include_hero_context():
            if self.hero_context_encoder_ is None:
                raise RuntimeError(
                    "FeatureBuilderV2 must be fitted before transform()."
                )
            hero_context_features = self.hero_context_encoder_.transform(
                matches_df,
                player_df,
            )

        return self._transform_core(
            matches_df=matches_df,
            player_df=player_df,
            heroes_df=heroes_df,
            player_history_features=history_features,
            draft_relation_features=draft_relation_features,
            hero_context_features=hero_context_features,
        )

    def _transform_core(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
        player_history_features: cudf.DataFrame | None = None,
        draft_relation_features: cudf.DataFrame | None = None,
        hero_context_features: cudf.DataFrame | None = None,
    ):
        matches_df = matches_df.reset_index(drop=True)

        features = (
            matches_df[["match_id"]].reset_index().rename(columns={"index": "__row_id"})
        )

        date_feats = self._build_date_features(matches_df).reset_index(drop=True)
        for col in date_feats.columns:
            features[col] = date_feats[col]

        match_feats = self._build_match_features(matches_df).reset_index(drop=True)
        for col in match_feats.columns:
            features[col] = match_feats[col]

        hero_bow = self._build_hero_bow(matches_df, player_df)
        features = features.merge(hero_bow, on="match_id", how="left")

        if self._should_include_hero_meta():
            hero_meta = self._build_hero_meta(matches_df, player_df, heroes_df)
            features = features.merge(hero_meta, on="match_id", how="left")

        if player_history_features is not None:
            features = features.merge(
                player_history_features, on="match_id", how="left"
            )

        if draft_relation_features is not None:
            features = features.merge(
                draft_relation_features, on="match_id", how="left"
            )

        if hero_context_features is not None:
            features = features.merge(hero_context_features, on="match_id", how="left")

        features = features.fillna(0)
        features = features.sort_values("__row_id").reset_index(drop=True)

        feature_names = [
            c for c in features.columns if c not in {"match_id", "__row_id"}
        ]

        if self.feature_names_:
            for col in self.feature_names_:
                if col not in features.columns:
                    features[col] = 0

            features = features[["__row_id", "match_id"] + self.feature_names_]
            feature_names = self.feature_names_
        else:
            features = features[["__row_id", "match_id"] + feature_names]

        for col in feature_names:
            if str(features[col].dtype) == "bool":
                features[col] = features[col].astype("int8")
            elif "float" in str(features[col].dtype):
                features[col] = features[col].astype("float32")
            else:
                features[col] = features[col].astype("int32")

        feature_hash = hash_feature_names(feature_names)
        return (
            features[feature_names],
            feature_names,
            feature_hash,
            features["match_id"],
        )

    def get_feature_groups(self) -> List[str]:
        groups = ["date_ohe", "region_ohe", "avg_mmr", "hero_bow"]

        if self._should_include_game_mode_ohe():
            groups.append("game_mode_ohe")
        if self._should_include_patch_date_features():
            groups.append("patch_date")
        if self._should_include_hero_meta():
            groups.append("hero_meta")
        if self._should_include_player_history():
            groups.append("player_history")
        if self._should_include_draft_relations():
            groups.append("draft_relations")
        if self._should_include_hero_context():
            groups.append("hero_context")

        return groups
