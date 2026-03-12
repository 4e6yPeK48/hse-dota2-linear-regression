from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import ast
import re
import numpy as np
import pandas as pd
import cudf
from src.config import RunConfig
from src.hashers import hash_feature_names


@dataclass
class CleanStats:
    total_rows: int
    kept_rows: int
    kept_matches: int
    bad_zero_hero_matches: int
    bad_invalid_hero_matches: int
    bad_duplicate_hero_matches: int
    bad_side_count_matches: int


def sanitize_feature_name(name: str) -> str:
    if name in {"match_id", "__row_id"}:
        return name

    name = str(name).strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^0-9A-Za-z_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def clean_player_picks(
    player_df: cudf.DataFrame,
    match_ids: cudf.Series,
    heroes_df: cudf.DataFrame,
) -> Tuple[cudf.DataFrame, Dict[str, int]]:
    valid_hero_ids = heroes_df["id"].dropna().astype("int32").unique()

    picks = player_df[["match_id", "player_slot", "hero_id"]].copy()
    total_rows = int(len(picks))

    picks = picks[picks["match_id"].isin(match_ids)]

    valid_slots = ((picks["player_slot"] >= 0) & (picks["player_slot"] <= 4)) | (
        (picks["player_slot"] >= 128) & (picks["player_slot"] <= 132)
    )
    picks = picks[valid_slots]

    bad_zero = picks.loc[picks["hero_id"] == 0, "match_id"].drop_duplicates()
    bad_invalid = picks.loc[
        ~picks["hero_id"].isin(valid_hero_ids), "match_id"
    ].drop_duplicates()

    dup_counts = picks.groupby(["match_id", "hero_id"]).size().reset_index(name="n")
    bad_dups = dup_counts.loc[dup_counts["n"] > 1, "match_id"].drop_duplicates()

    picks["is_radiant"] = (picks["player_slot"] <= 4).astype("int8")

    rad_counts = (
        picks.loc[picks["is_radiant"] == 1]
        .groupby("match_id")
        .size()
        .reset_index(name="radiant_n")
    )
    dire_counts = (
        picks.loc[picks["is_radiant"] == 0]
        .groupby("match_id")
        .size()
        .reset_index(name="dire_n")
    )

    side_counts = rad_counts.merge(dire_counts, on="match_id", how="outer").fillna(0)
    bad_side_counts = side_counts.loc[
        (side_counts["radiant_n"] != 5) | (side_counts["dire_n"] != 5), "match_id"
    ].drop_duplicates()

    bad_matches = cudf.concat(
        [bad_zero, bad_invalid, bad_dups, bad_side_counts],
        ignore_index=True,
    ).drop_duplicates()

    clean = picks.loc[
        ~picks["match_id"].isin(bad_matches),
        ["match_id", "player_slot", "hero_id"],
    ].copy()
    clean = clean.sort_values(["match_id", "player_slot"]).reset_index(drop=True)

    stats = CleanStats(
        total_rows=total_rows,
        kept_rows=int(len(clean)),
        kept_matches=int(clean["match_id"].nunique()),
        bad_zero_hero_matches=int(len(bad_zero)),
        bad_invalid_hero_matches=int(len(bad_invalid)),
        bad_duplicate_hero_matches=int(len(bad_dups)),
        bad_side_count_matches=int(len(bad_side_counts)),
    )

    return clean, stats.__dict__


class FeatureBuilderV1:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.avg_mmr_fill_value_: float | None = None
        self.region_categories_: List[str] = []
        self.game_mode_categories_: List[int] = []
        self.hero_ids_: List[int] = []
        self.primary_attr_categories_: List[str] = []
        self.attack_type_categories_: List[str] = []
        self.feature_names_: List[str] = []
        self.feature_hash_: str | None = None
        self.role_categories_: List[str] = []

    def fit(
        self,
        train_matches: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ):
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
        self.role_categories_ = (
            self._extract_role_categories(heroes_df)
            if getattr(self.cfg, "include_hero_roles", False)
            else []
        )

        X, feature_names, feature_hash, _ = self.transform(
            train_matches, player_df, heroes_df
        )
        self.feature_names_ = feature_names
        self.feature_hash_ = feature_hash
        return self

    def fit_transform(
        self,
        train_matches: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ):
        self.fit(train_matches, player_df, heroes_df)
        return self.transform(train_matches, player_df, heroes_df)

    def transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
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

        hero_feats = self._build_hero_features(matches_df, player_df)
        features = features.merge(hero_feats, on="match_id", how="left")

        if self.cfg.include_hero_meta:
            hero_meta = self._build_hero_meta(matches_df, player_df, heroes_df)
            features = features.merge(hero_meta, on="match_id", how="left")

        features = features.fillna(0)

        features = features.sort_values("__row_id").reset_index(drop=True)

        rename_map = {
            c: sanitize_feature_name(c)
            for c in features.columns
            if c not in {"match_id", "__row_id"}
        }
        features = features.rename(columns=rename_map)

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
        groups = ["date", "region_ohe", "game_mode_ohe", "avg_mmr", "hero_bow"]
        if self.cfg.include_hero_meta:
            groups.append("hero_meta")
        if getattr(self.cfg, "include_hero_roles", False) and self.role_categories_:
            groups.append("hero_roles")
        return groups

    def _build_date_features(self, matches_df: cudf.DataFrame) -> cudf.DataFrame:
        out = cudf.DataFrame()
        date_series = matches_df["date"]

        out["month"] = date_series.dt.month.fillna(0).astype("int8")
        out["day"] = date_series.dt.day.fillna(0).astype("int8")
        out["weekday"] = date_series.dt.weekday.fillna(0).astype("int8")
        out["is_weekend"] = (out["weekday"] >= 5).astype("int8")

        patch_date = pd.Timestamp(self.cfg.patch_date)
        delta_days = (date_series - patch_date).dt.days.fillna(0).astype("int32")
        delta_days_nonneg = delta_days.clip(lower=0)

        out["is_post_patch"] = (date_series >= patch_date).astype("int8")
        out["days_since_patch"] = delta_days_nonneg.astype("int16")
        out["is_patch_transition"] = (
            (delta_days_nonneg >= 0)
            & (delta_days_nonneg <= self.cfg.patch_transition_days)
        ).astype("int8")

        return out

    def _build_match_features(self, matches_df: cudf.DataFrame) -> cudf.DataFrame:
        out = cudf.DataFrame()

        avg_mmr = matches_df["avg_mmr"].astype("float32")
        out["avg_mmr_missing"] = avg_mmr.isna().astype("int8")
        out["avg_mmr"] = avg_mmr.fillna(self.avg_mmr_fill_value_).astype("float32")

        region = matches_df["region"].fillna("__MISSING__").astype("str")
        for cat in self.region_categories_:
            out[f"region__{cat}"] = region.eq(cat).astype("int8")

        game_mode = matches_df["game_mode"].fillna(-1).astype("int32")
        for cat in self.game_mode_categories_:
            out[f"game_mode__{cat}"] = game_mode.eq(cat).astype("int8")

        return out

    def _build_hero_bow(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        match_ids = matches_df["match_id"]
        picks = player_df[player_df["match_id"].isin(match_ids)][
            ["match_id", "player_slot", "hero_id"]
        ].copy()

        if len(picks) == 0:
            empty = cudf.DataFrame({"match_id": match_ids})
            for hero_id in self.hero_ids_:
                empty[f"hero__{hero_id}"] = 0
            return empty

        picks["sign"] = (2 * (picks["player_slot"] <= 4).astype("int8") - 1).astype(
            "int8"
        )
        picks = (
            picks.groupby(["match_id", "hero_id"]).agg({"sign": "sum"}).reset_index()
        )

        bow = (
            picks.pivot(index="match_id", columns="hero_id", values="sign")
            .reset_index()
            .fillna(0)
        )

        rename_map = {
            hero_id: f"hero__{hero_id}"
            for hero_id in self.hero_ids_
            if hero_id in bow.columns
        }
        bow = bow.rename(columns=rename_map)

        for hero_id in self.hero_ids_:
            col = f"hero__{hero_id}"
            if col not in bow.columns:
                bow[col] = 0
            bow[col] = bow[col].astype("int8")

        hero_cols = [f"hero__{hero_id}" for hero_id in self.hero_ids_]
        return bow[["match_id"] + hero_cols]

    def _build_hero_meta(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
        heroes_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        match_ids = matches_df["match_id"]
        picks = player_df[player_df["match_id"].isin(match_ids)][
            ["match_id", "player_slot", "hero_id"]
        ].copy()

        meta_cols = ["id"] + self.cfg.hero_numeric_cols + self.cfg.hero_categorical_cols
        heroes_meta = heroes_df[meta_cols].copy()
        heroes_meta = heroes_meta.rename(columns={"id": "hero_id"})

        if getattr(self.cfg, "include_hero_roles", False):
            role_ohe = self._build_hero_roles_ohe(heroes_df)
            if len(role_ohe.columns) > 1:
                heroes_meta = heroes_meta.merge(role_ohe, on="hero_id", how="left")

        if len(picks) == 0:
            empty = cudf.DataFrame({"match_id": match_ids})
            return empty

        picks["is_radiant"] = (picks["player_slot"] <= 4).astype("int8")
        picks = picks.merge(heroes_meta, on="hero_id", how="left")

        base = cudf.DataFrame({"match_id": match_ids})

        rad = (
            picks.loc[picks["is_radiant"] == 1]
            .groupby("match_id")[self.cfg.hero_numeric_cols]
            .sum()
            .reset_index()
        )
        dire = (
            picks.loc[picks["is_radiant"] == 0]
            .groupby("match_id")[self.cfg.hero_numeric_cols]
            .sum()
            .reset_index()
        )

        rad = rad.rename(
            columns={c: f"hero_meta_radiant__{c}" for c in self.cfg.hero_numeric_cols}
        )
        dire = dire.rename(
            columns={c: f"hero_meta_dire__{c}" for c in self.cfg.hero_numeric_cols}
        )

        out = (
            base.merge(rad, on="match_id", how="left")
            .merge(dire, on="match_id", how="left")
            .fillna(0)
        )

        for c in self.cfg.hero_numeric_cols:
            out[f"hero_meta_diff__{c}"] = (
                out[f"hero_meta_radiant__{c}"] - out[f"hero_meta_dire__{c}"]
            ).astype("float32")

        out = self._add_team_categorical_counts(
            out=out,
            picks=picks,
            source_col="primary_attr",
            categories=self.primary_attr_categories_,
        )
        out = self._add_team_categorical_counts(
            out=out,
            picks=picks,
            source_col="attack_type",
            categories=self.attack_type_categories_,
        )
        if getattr(self.cfg, "include_hero_roles", False):
            out = self._add_team_role_features(out=out, picks=picks)

        return out

    def _use_tree_hero_encoding(self) -> bool:
        mode = getattr(self.cfg, "hero_encoding_mode", "auto")
        if mode == "signed":
            return False
        if mode == "sides":
            return True
        return getattr(self.cfg, "model_name", "logreg") in {"xgb", "lgbm"}

    def _build_hero_features(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        if self._use_tree_hero_encoding():
            return self._build_hero_side_ohe(matches_df, player_df)
        return self._build_hero_bow(matches_df, player_df)

    def _build_hero_side_ohe(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        match_ids = matches_df["match_id"]
        picks = player_df[player_df["match_id"].isin(match_ids)][
            ["match_id", "player_slot", "hero_id"]
        ].copy()

        if len(picks) == 0:
            empty = cudf.DataFrame({"match_id": match_ids})
            for hero_id in self.hero_ids_:
                empty[f"hero_radiant__{hero_id}"] = 0
                empty[f"hero_dire__{hero_id}"] = 0
            return empty

        picks["is_radiant"] = (picks["player_slot"] <= 4).astype("int8")
        picks["value"] = 1

        rad = (
            picks.loc[picks["is_radiant"] == 1, ["match_id", "hero_id", "value"]]
            .pivot(index="match_id", columns="hero_id", values="value")
            .reset_index()
            .fillna(0)
        )
        dire = (
            picks.loc[picks["is_radiant"] == 0, ["match_id", "hero_id", "value"]]
            .pivot(index="match_id", columns="hero_id", values="value")
            .reset_index()
            .fillna(0)
        )

        rad = rad.rename(
            columns={
                hero_id: f"hero_radiant__{hero_id}"
                for hero_id in self.hero_ids_
                if hero_id in rad.columns
            }
        )
        dire = dire.rename(
            columns={
                hero_id: f"hero_dire__{hero_id}"
                for hero_id in self.hero_ids_
                if hero_id in dire.columns
            }
        )

        out = cudf.DataFrame({"match_id": match_ids})
        out = (
            out.merge(rad, on="match_id", how="left")
            .merge(dire, on="match_id", how="left")
            .fillna(0)
        )

        for hero_id in self.hero_ids_:
            r_col = f"hero_radiant__{hero_id}"
            d_col = f"hero_dire__{hero_id}"
            if r_col not in out.columns:
                out[r_col] = 0
            if d_col not in out.columns:
                out[d_col] = 0
            out[r_col] = out[r_col].astype("int8")
            out[d_col] = out[d_col].astype("int8")

        hero_cols = []
        for hero_id in self.hero_ids_:
            hero_cols.append(f"hero_radiant__{hero_id}")
            hero_cols.append(f"hero_dire__{hero_id}")

        return out[["match_id"] + hero_cols]

    def _add_team_categorical_counts(
        self,
        out: cudf.DataFrame,
        picks: cudf.DataFrame,
        source_col: str,
        categories: List[str],
    ) -> cudf.DataFrame:
        picks = picks.copy()
        picks[source_col] = picks[source_col].fillna("__MISSING__").astype("str")

        for side_value, side_name in [(1, "radiant"), (0, "dire")]:
            part = picks.loc[
                picks["is_radiant"] == side_value,
                ["match_id", source_col],
            ].copy()

            for cat in categories:
                cnt = (
                    part.loc[part[source_col] == cat]
                    .groupby("match_id")
                    .size()
                    .reset_index(name=f"hero_meta_{side_name}__{source_col}__{cat}")
                )
                out = out.merge(cnt, on="match_id", how="left")

        out = out.fillna(0)

        for cat in categories:
            r_col = f"hero_meta_radiant__{source_col}__{cat}"
            d_col = f"hero_meta_dire__{source_col}__{cat}"
            if r_col not in out.columns:
                out[r_col] = 0
            if d_col not in out.columns:
                out[d_col] = 0
            out[f"hero_meta_diff__{source_col}__{cat}"] = (
                out[r_col] - out[d_col]
            ).astype("int8")

        return out

    @staticmethod
    def _parse_roles_cell(value: object) -> List[str]:
        if value is None:
            return []

        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []

        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass

        text = text.strip("[]")
        parts = [p.strip().strip("'\"") for p in text.split(",")]
        return [p for p in parts if p]

    def _extract_role_categories(self, heroes_df: cudf.DataFrame) -> List[str]:
        if "roles" not in heroes_df.columns:
            return []

        pdf = heroes_df[["roles"]].to_pandas()
        cats = set()

        for value in pdf["roles"].tolist():
            cats.update(self._parse_roles_cell(value))

        return sorted(cats)

    def _build_hero_roles_ohe(self, heroes_df: cudf.DataFrame) -> cudf.DataFrame:
        base = cudf.DataFrame({"hero_id": heroes_df["id"].astype("int32")})

        if "roles" not in heroes_df.columns or not self.role_categories_:
            return base

        pdf = heroes_df[["id", "roles"]].to_pandas()
        records = []

        for hero_id, roles in pdf.itertuples(index=False, name=None):
            parsed = set(self._parse_roles_cell(roles))
            rec = {"hero_id": int(hero_id)}
            for role in self.role_categories_:
                rec[f"hero_role__{role}"] = np.int8(role in parsed)
            records.append(rec)

        return cudf.from_pandas(pd.DataFrame.from_records(records))

    def _add_team_role_features(
        self,
        out: cudf.DataFrame,
        picks: cudf.DataFrame,
    ) -> cudf.DataFrame:
        role_cols = [
            f"hero_role__{role}"
            for role in self.role_categories_
            if f"hero_role__{role}" in picks.columns
        ]
        if not role_cols:
            return out

        for side_value, side_name in [(1, "radiant"), (0, "dire")]:
            part = picks.loc[
                picks["is_radiant"] == side_value,
                ["match_id"] + role_cols,
            ].copy()

            agg = part.groupby("match_id")[role_cols].sum().reset_index()
            agg = agg.rename(
                columns={c: f"hero_meta_{side_name}__{c}" for c in role_cols}
            )
            out = out.merge(agg, on="match_id", how="left")

        out = out.fillna(0)

        out["hero_meta_radiant__role_coverage"] = 0
        out["hero_meta_dire__role_coverage"] = 0

        for role in self.role_categories_:
            r_col = f"hero_meta_radiant__hero_role__{role}"
            d_col = f"hero_meta_dire__hero_role__{role}"

            if r_col not in out.columns:
                out[r_col] = 0
            if d_col not in out.columns:
                out[d_col] = 0

            out[r_col] = out[r_col].astype("int8")
            out[d_col] = out[d_col].astype("int8")

            out[f"hero_meta_diff__hero_role__{role}"] = (
                out[r_col] - out[d_col]
            ).astype("int8")

            out["hero_meta_radiant__role_coverage"] = (
                out["hero_meta_radiant__role_coverage"]
                + (out[r_col] > 0).astype("int8")
            ).astype("int8")
            out["hero_meta_dire__role_coverage"] = (
                out["hero_meta_dire__role_coverage"] + (out[d_col] > 0).astype("int8")
            ).astype("int8")

        out["hero_meta_diff__role_coverage"] = (
            out["hero_meta_radiant__role_coverage"]
            - out["hero_meta_dire__role_coverage"]
        ).astype("int8")

        if not getattr(self.cfg, "include_role_flags", False):
            return out

        if "Support" in self.role_categories_:
            rs = "hero_meta_radiant__hero_role__Support"
            ds = "hero_meta_dire__hero_role__Support"
            out["hero_role_flag__radiant_no_support"] = (out[rs] == 0).astype("int8")
            out["hero_role_flag__dire_no_support"] = (out[ds] == 0).astype("int8")
            out["hero_role_flag__diff__no_support"] = (
                out["hero_role_flag__radiant_no_support"]
                - out["hero_role_flag__dire_no_support"]
            ).astype("int8")

        if "Carry" in self.role_categories_:
            rc = "hero_meta_radiant__hero_role__Carry"
            dc = "hero_meta_dire__hero_role__Carry"
            out["hero_role_flag__radiant_too_many_carries"] = (out[rc] >= 4).astype(
                "int8"
            )
            out["hero_role_flag__dire_too_many_carries"] = (out[dc] >= 4).astype("int8")
            out["hero_role_flag__diff__too_many_carries"] = (
                out["hero_role_flag__radiant_too_many_carries"]
                - out["hero_role_flag__dire_too_many_carries"]
            ).astype("int8")

        if "Initiator" in self.role_categories_:
            ri = "hero_meta_radiant__hero_role__Initiator"
            di = "hero_meta_dire__hero_role__Initiator"
            out["hero_role_flag__radiant_no_initiator"] = (out[ri] == 0).astype("int8")
            out["hero_role_flag__dire_no_initiator"] = (out[di] == 0).astype("int8")
            out["hero_role_flag__diff__no_initiator"] = (
                out["hero_role_flag__radiant_no_initiator"]
                - out["hero_role_flag__dire_no_initiator"]
            ).astype("int8")

        if "Initiator" in self.role_categories_ and "Nuker" in self.role_categories_:
            ri = "hero_meta_radiant__hero_role__Initiator"
            di = "hero_meta_dire__hero_role__Initiator"
            rn = "hero_meta_radiant__hero_role__Nuker"
            dn = "hero_meta_dire__hero_role__Nuker"

            out["hero_role_flag__radiant_initiator_plus_nuker"] = (
                (out[ri] > 0) & (out[rn] > 0)
            ).astype("int8")
            out["hero_role_flag__dire_initiator_plus_nuker"] = (
                (out[di] > 0) & (out[dn] > 0)
            ).astype("int8")
            out["hero_role_flag__diff__initiator_plus_nuker"] = (
                out["hero_role_flag__radiant_initiator_plus_nuker"]
                - out["hero_role_flag__dire_initiator_plus_nuker"]
            ).astype("int8")

        if "Support" in self.role_categories_ and "Carry" in self.role_categories_:
            rs = "hero_meta_radiant__hero_role__Support"
            ds = "hero_meta_dire__hero_role__Support"
            rc = "hero_meta_radiant__hero_role__Carry"
            dc = "hero_meta_dire__hero_role__Carry"

            out["hero_role_balance__radiant__support_minus_carry"] = (
                out[rs] - out[rc]
            ).astype("int8")
            out["hero_role_balance__dire__support_minus_carry"] = (
                out[ds] - out[dc]
            ).astype("int8")
            out["hero_role_balance__diff__support_minus_carry"] = (
                out["hero_role_balance__radiant__support_minus_carry"]
                - out["hero_role_balance__dire__support_minus_carry"]
            ).astype("int8")

        return out
