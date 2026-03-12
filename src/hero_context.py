from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import cudf

ROW_HERO_CONTEXT_FEATURES = [
    "ctx_games_log",
    "ctx_pickrate",
    "ctx_winrate",
]


def _finalize_match_features(
    pdf: pd.DataFrame,
    default_pickrate: float,
) -> pd.DataFrame:
    out = (
        pdf[["match_id"]]
        .drop_duplicates()
        .sort_values("match_id")
        .reset_index(drop=True)
    )

    for side_value, side_name in ((1, "radiant"), (0, "dire")):
        part = pdf.loc[
            pdf["is_radiant"] == side_value,
            ["match_id"] + ROW_HERO_CONTEXT_FEATURES,
        ].copy()

        agg = part.groupby("match_id")[ROW_HERO_CONTEXT_FEATURES].mean().reset_index()
        agg = agg.rename(
            columns={
                c: f"hero_ctx_{side_name}__mean__{c}" for c in ROW_HERO_CONTEXT_FEATURES
            }
        )
        out = out.merge(agg, on="match_id", how="left")

    for c in ROW_HERO_CONTEXT_FEATURES:
        r_col = f"hero_ctx_radiant__mean__{c}"
        d_col = f"hero_ctx_dire__mean__{c}"

        if r_col not in out.columns:
            out[r_col] = 0.0 if c != "ctx_winrate" else 0.5
        if d_col not in out.columns:
            out[d_col] = 0.0 if c != "ctx_winrate" else 0.5

        if c == "ctx_winrate":
            out[r_col] = out[r_col].fillna(0.5)
            out[d_col] = out[d_col].fillna(0.5)
        elif c == "ctx_pickrate":
            out[r_col] = out[r_col].fillna(default_pickrate)
            out[d_col] = out[d_col].fillna(default_pickrate)
        else:
            out[r_col] = out[r_col].fillna(0.0)
            out[d_col] = out[d_col].fillna(0.0)

        out[f"hero_ctx_diff__mean__{c}"] = (out[r_col] - out[d_col]).astype(np.float32)

    out["match_id"] = out["match_id"].astype(np.int64)
    for col in out.columns:
        if col != "match_id":
            out[col] = out[col].astype(np.float32)

    return out


class HeroContextEncoder:
    def __init__(
        self,
        prior_strength: float = 20.0,
        n_mmr_buckets: int = 8,
        patch_date: str = "2024-05-23",
    ):
        self.prior_strength = float(prior_strength)
        self.n_mmr_buckets = int(n_mmr_buckets)
        self.patch_date = pd.Timestamp(patch_date).normalize()

        self.bucket_edges_: Optional[np.ndarray] = None
        self.n_heroes_: int = 1
        self.default_pickrate_: float = 0.01

        self.hero_stats_: Optional[pd.DataFrame] = None
        self.bucket_stats_: Optional[pd.DataFrame] = None

    def _fit_bucket_edges(self, matches_df: cudf.DataFrame) -> None:
        mmr = matches_df["avg_mmr"].to_pandas().astype("float32")
        mmr = mmr[mmr.notna()]

        if len(mmr) == 0:
            self.bucket_edges_ = np.array([], dtype=np.float32)
            return

        quantiles = np.linspace(0.0, 1.0, self.n_mmr_buckets + 1)
        edges = np.unique(np.quantile(mmr.to_numpy(), quantiles).astype(np.float32))

        if len(edges) <= 2:
            self.bucket_edges_ = np.array([], dtype=np.float32)
            return

        self.bucket_edges_ = edges[1:-1]

    def _assign_bucket(self, avg_mmr: pd.Series) -> np.ndarray:
        values = pd.to_numeric(avg_mmr, errors="coerce").astype(np.float32)
        out = np.full(len(values), -1, dtype=np.int16)

        mask = values.notna().to_numpy()
        if mask.any():
            if self.bucket_edges_ is None or len(self.bucket_edges_) == 0:
                out[mask] = 0
            else:
                out[mask] = np.digitize(
                    values[mask].to_numpy(), self.bucket_edges_, right=False
                ).astype(np.int16)

        return out

    def _prepare_train_rows(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        self._fit_bucket_edges(matches_df)

        match_cols = ["match_id", "date", "avg_mmr", "radiant_win"]
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()
        joined = picks.merge(matches_df[match_cols], on="match_id", how="inner")

        pdf = joined.to_pandas()
        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)
        pdf["radiant_win"] = pdf["radiant_win"].astype(np.int8)
        pdf["player_win"] = np.where(
            pdf["is_radiant"] == 1, pdf["radiant_win"], 1 - pdf["radiant_win"]
        ).astype(np.int8)
        pdf["is_post_patch"] = (pdf["date"] >= self.patch_date).astype(np.int8)
        pdf["mmr_bucket"] = self._assign_bucket(pdf["avg_mmr"])

        self.n_heroes_ = max(1, int(pdf["hero_id"].nunique()))
        self.default_pickrate_ = float(1.0 / self.n_heroes_)

        pdf = pdf.sort_values(["date", "match_id", "player_slot"]).reset_index(
            drop=True
        )
        return pdf

    def _prepare_future_rows(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        match_cols = ["match_id", "date", "avg_mmr"]
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()
        joined = picks.merge(matches_df[match_cols], on="match_id", how="inner")

        pdf = joined.to_pandas()
        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)
        pdf["is_post_patch"] = (pdf["date"] >= self.patch_date).astype(np.int8)
        pdf["mmr_bucket"] = self._assign_bucket(pdf["avg_mmr"])

        pdf = pdf.sort_values(["date", "match_id", "player_slot"]).reset_index(
            drop=True
        )
        return pdf

    def _build_daily_train_stats(self, pdf: pd.DataFrame) -> pd.DataFrame:
        daily = pdf.groupby(
            ["date", "is_post_patch", "mmr_bucket", "hero_id"], as_index=False
        ).agg(
            games=("player_win", "size"),
            wins=("player_win", "sum"),
        )

        bucket_daily = pdf.groupby(
            ["date", "is_post_patch", "mmr_bucket"], as_index=False
        ).agg(bucket_picks=("hero_id", "size"))

        daily = daily.sort_values(
            ["is_post_patch", "mmr_bucket", "hero_id", "date"]
        ).reset_index(drop=True)
        bucket_daily = bucket_daily.sort_values(
            ["is_post_patch", "mmr_bucket", "date"]
        ).reset_index(drop=True)

        daily["hero_games_before_date"] = (
            daily.groupby(["is_post_patch", "mmr_bucket", "hero_id"])["games"].cumsum()
            - daily["games"]
        ).astype(np.float32)

        daily["hero_wins_before_date"] = (
            daily.groupby(["is_post_patch", "mmr_bucket", "hero_id"])["wins"].cumsum()
            - daily["wins"]
        ).astype(np.float32)

        bucket_daily["bucket_picks_before_date"] = (
            bucket_daily.groupby(["is_post_patch", "mmr_bucket"])[
                "bucket_picks"
            ].cumsum()
            - bucket_daily["bucket_picks"]
        ).astype(np.float32)

        daily = daily.merge(
            bucket_daily[
                ["date", "is_post_patch", "mmr_bucket", "bucket_picks_before_date"]
            ],
            on=["date", "is_post_patch", "mmr_bucket"],
            how="left",
        )

        pick_prior = 1.0
        denom = daily["bucket_picks_before_date"].astype(np.float32) + np.float32(
            pick_prior * self.n_heroes_
        )

        daily["ctx_games_log"] = np.log1p(daily["hero_games_before_date"]).astype(
            np.float32
        )
        daily["ctx_pickrate"] = (
            (
                daily["hero_games_before_date"].astype(np.float32)
                + np.float32(pick_prior)
            )
            / denom
        ).astype(np.float32)
        daily["ctx_winrate"] = (
            (
                daily["hero_wins_before_date"].astype(np.float32)
                + np.float32(self.prior_strength * 0.5)
            )
            / (
                daily["hero_games_before_date"].astype(np.float32)
                + np.float32(self.prior_strength)
            )
        ).astype(np.float32)

        return daily

    def _fit_terminal_tables(self, pdf: pd.DataFrame) -> None:
        hero_stats = pdf.groupby(
            ["is_post_patch", "mmr_bucket", "hero_id"], as_index=False
        ).agg(
            hero_games=("player_win", "size"),
            hero_wins=("player_win", "sum"),
        )
        bucket_stats = pdf.groupby(["is_post_patch", "mmr_bucket"], as_index=False).agg(
            bucket_picks=("hero_id", "size")
        )

        pick_prior = 1.0

        hero_stats["ctx_games_log"] = np.log1p(
            hero_stats["hero_games"].astype(np.float32)
        ).astype(np.float32)
        hero_stats["ctx_winrate"] = (
            (
                hero_stats["hero_wins"].astype(np.float32)
                + np.float32(self.prior_strength * 0.5)
            )
            / (
                hero_stats["hero_games"].astype(np.float32)
                + np.float32(self.prior_strength)
            )
        ).astype(np.float32)

        hero_stats = hero_stats.merge(
            bucket_stats,
            on=["is_post_patch", "mmr_bucket"],
            how="left",
        )

        hero_stats["ctx_pickrate"] = (
            (hero_stats["hero_games"].astype(np.float32) + np.float32(pick_prior))
            / (
                hero_stats["bucket_picks"].astype(np.float32)
                + np.float32(pick_prior * self.n_heroes_)
            )
        ).astype(np.float32)

        self.hero_stats_ = hero_stats[
            [
                "is_post_patch",
                "mmr_bucket",
                "hero_id",
                "ctx_games_log",
                "ctx_pickrate",
                "ctx_winrate",
            ]
        ].copy()

        self.bucket_stats_ = bucket_stats.copy()

    def fit(self, matches_df: cudf.DataFrame, player_df: cudf.DataFrame):
        pdf = self._prepare_train_rows(matches_df, player_df)
        self._fit_terminal_tables(pdf)
        return self

    def fit_transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        pdf = self._prepare_train_rows(matches_df, player_df)
        daily = self._build_daily_train_stats(pdf)

        pdf_with_ctx = pdf.merge(
            daily[
                [
                    "date",
                    "is_post_patch",
                    "mmr_bucket",
                    "hero_id",
                    "ctx_games_log",
                    "ctx_pickrate",
                    "ctx_winrate",
                ]
            ],
            on=["date", "is_post_patch", "mmr_bucket", "hero_id"],
            how="left",
        )

        pdf_with_ctx["ctx_games_log"] = (
            pdf_with_ctx["ctx_games_log"].fillna(0.0).astype(np.float32)
        )
        pdf_with_ctx["ctx_pickrate"] = (
            pdf_with_ctx["ctx_pickrate"]
            .fillna(self.default_pickrate_)
            .astype(np.float32)
        )
        pdf_with_ctx["ctx_winrate"] = (
            pdf_with_ctx["ctx_winrate"].fillna(0.5).astype(np.float32)
        )

        self._fit_terminal_tables(pdf)

        match_features = _finalize_match_features(
            pdf_with_ctx,
            default_pickrate=self.default_pickrate_,
        )
        return cudf.from_pandas(match_features)

    def transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        if self.hero_stats_ is None:
            raise RuntimeError("HeroContextEncoder must be fitted before transform().")

        pdf = self._prepare_future_rows(matches_df, player_df)

        pdf = pdf.merge(
            self.hero_stats_,
            on=["is_post_patch", "mmr_bucket", "hero_id"],
            how="left",
        )

        pdf["ctx_games_log"] = pdf["ctx_games_log"].fillna(0.0).astype(np.float32)
        pdf["ctx_pickrate"] = (
            pdf["ctx_pickrate"].fillna(self.default_pickrate_).astype(np.float32)
        )
        pdf["ctx_winrate"] = pdf["ctx_winrate"].fillna(0.5).astype(np.float32)

        match_features = _finalize_match_features(
            pdf,
            default_pickrate=self.default_pickrate_,
        )
        return cudf.from_pandas(match_features)
