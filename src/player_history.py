from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import cudf

ROW_HISTORY_FEATURES = [
    "hist_hero_games_log",
    "hist_hero_recent_games_log",
    "hist_hero_recent_winrate",
]


def _finalize_match_features(pdf: pd.DataFrame) -> pd.DataFrame:
    out = (
        pdf[["match_id"]]
        .drop_duplicates()
        .sort_values("match_id")
        .reset_index(drop=True)
    )

    for side_value, side_name in ((1, "radiant"), (0, "dire")):
        part = pdf.loc[
            pdf["is_radiant"] == side_value,
            ["match_id"] + ROW_HISTORY_FEATURES,
        ].copy()

        agg = part.groupby("match_id")[ROW_HISTORY_FEATURES].mean().reset_index()
        agg = agg.rename(
            columns={
                c: f"player_hist_{side_name}__mean__{c}" for c in ROW_HISTORY_FEATURES
            }
        )
        out = out.merge(agg, on="match_id", how="left")

    out = out.fillna(0.0)

    for c in ROW_HISTORY_FEATURES:
        r_col = f"player_hist_radiant__mean__{c}"
        d_col = f"player_hist_dire__mean__{c}"
        out[f"player_hist_diff__mean__{c}"] = (out[r_col] - out[d_col]).astype(
            np.float32
        )

    out["match_id"] = out["match_id"].astype(np.int64)
    for col in out.columns:
        if col != "match_id":
            out[col] = out[col].astype(np.float32)

    return out


class PlayerHistoryEncoder:
    def __init__(
        self,
        prior_strength: float = 20.0,
        recent_window_days: int = 30,
        patch_date: str = "2024-05-23",
    ):
        self.prior_strength = float(prior_strength)
        self.recent_window_days = int(recent_window_days)
        self.patch_date = pd.Timestamp(patch_date).normalize()
        self.hero_stats_: Optional[pd.DataFrame] = None

    def _prepare_train_rows(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        cols = ["match_id", "date", "radiant_win"]
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()

        joined = picks.merge(matches_df[cols], on="match_id", how="inner")
        pdf = joined.to_pandas()

        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)
        pdf["radiant_win"] = pdf["radiant_win"].astype(np.int8)
        pdf["player_win"] = np.where(
            pdf["is_radiant"] == 1,
            pdf["radiant_win"],
            1 - pdf["radiant_win"],
        ).astype(np.int8)
        pdf["is_post_patch"] = (pdf["date"] >= self.patch_date).astype(np.int8)

        pdf = pdf.sort_values(["date", "match_id", "player_slot"]).reset_index(
            drop=True
        )
        return pdf

    def _prepare_future_rows(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        cols = ["match_id", "date"]
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()

        joined = picks.merge(matches_df[cols], on="match_id", how="inner")
        pdf = joined.to_pandas()

        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)
        pdf["is_post_patch"] = (pdf["date"] >= self.patch_date).astype(np.int8)

        pdf = pdf.sort_values(["date", "match_id", "player_slot"]).reset_index(
            drop=True
        )
        return pdf

    def _build_daily_train_stats(self, pdf: pd.DataFrame) -> pd.DataFrame:
        daily = pdf.groupby(["date", "hero_id", "is_post_patch"], as_index=False).agg(
            games=("player_win", "size"),
            wins=("player_win", "sum"),
        )

        daily = daily.sort_values(["is_post_patch", "hero_id", "date"]).reset_index(
            drop=True
        )

        daily["hero_games_before_date"] = (
            daily.groupby(["is_post_patch", "hero_id"])["games"].cumsum()
            - daily["games"]
        ).astype(np.float32)
        daily["hist_hero_games_log"] = np.log1p(daily["hero_games_before_date"]).astype(
            np.float32
        )

        pieces = []
        window = f"{self.recent_window_days}D"

        for (_, _), grp in daily.groupby(["is_post_patch", "hero_id"], sort=False):
            g = grp.sort_values("date").copy().set_index("date")

            recent_games = (
                g["games"].rolling(window=window, closed="left").sum().fillna(0.0)
            )
            recent_wins = (
                g["wins"].rolling(window=window, closed="left").sum().fillna(0.0)
            )

            g["recent_games"] = recent_games.astype(np.float32)
            g["recent_wins"] = recent_wins.astype(np.float32)
            g["hist_hero_recent_games_log"] = np.log1p(g["recent_games"]).astype(
                np.float32
            )
            g["hist_hero_recent_winrate"] = (
                (g["recent_wins"] + self.prior_strength * 0.5)
                / (g["recent_games"] + self.prior_strength)
            ).astype(np.float32)

            pieces.append(g.reset_index())

        if pieces:
            daily = pd.concat(pieces, ignore_index=True)
        else:
            daily["hist_hero_recent_games_log"] = np.float32(0.0)
            daily["hist_hero_recent_winrate"] = np.float32(0.5)

        return daily

    def _fit_terminal_tables(self, pdf: pd.DataFrame) -> None:
        long_stats = (
            pdf.groupby(["is_post_patch", "hero_id"], as_index=False)
            .size()
            .rename(columns={"size": "hero_total_games"})
        )
        long_stats["hist_hero_games_log"] = np.log1p(
            long_stats["hero_total_games"].astype(np.float32)
        ).astype(np.float32)

        daily = pdf.groupby(["date", "hero_id", "is_post_patch"], as_index=False).agg(
            games=("player_win", "size"),
            wins=("player_win", "sum"),
        )

        recent_parts = []
        for regime_value, grp in daily.groupby("is_post_patch", sort=False):
            grp = grp.sort_values("date").reset_index(drop=True)
            if grp.empty:
                continue

            end_date = grp["date"].max()
            start_exclusive = end_date - pd.Timedelta(days=self.recent_window_days)

            tail = grp.loc[
                (grp["date"] > start_exclusive) & (grp["date"] <= end_date)
            ].copy()

            hero_recent = tail.groupby("hero_id", as_index=False).agg(
                recent_games=("games", "sum"),
                recent_wins=("wins", "sum"),
            )
            hero_recent["is_post_patch"] = regime_value
            hero_recent["hist_hero_recent_games_log"] = np.log1p(
                hero_recent["recent_games"].astype(np.float32)
            ).astype(np.float32)
            hero_recent["hist_hero_recent_winrate"] = (
                (
                    hero_recent["recent_wins"].astype(np.float32)
                    + self.prior_strength * 0.5
                )
                / (hero_recent["recent_games"].astype(np.float32) + self.prior_strength)
            ).astype(np.float32)

            recent_parts.append(
                hero_recent[
                    [
                        "is_post_patch",
                        "hero_id",
                        "hist_hero_recent_games_log",
                        "hist_hero_recent_winrate",
                    ]
                ]
            )

        if recent_parts:
            recent_stats = pd.concat(recent_parts, ignore_index=True)
        else:
            recent_stats = pd.DataFrame(
                columns=[
                    "is_post_patch",
                    "hero_id",
                    "hist_hero_recent_games_log",
                    "hist_hero_recent_winrate",
                ]
            )

        stats = long_stats.merge(
            recent_stats,
            on=["is_post_patch", "hero_id"],
            how="left",
        )

        stats["hist_hero_recent_games_log"] = (
            stats["hist_hero_recent_games_log"].fillna(0.0).astype(np.float32)
        )
        stats["hist_hero_recent_winrate"] = (
            stats["hist_hero_recent_winrate"].fillna(0.5).astype(np.float32)
        )

        self.hero_stats_ = stats[
            [
                "is_post_patch",
                "hero_id",
                "hist_hero_games_log",
                "hist_hero_recent_games_log",
                "hist_hero_recent_winrate",
            ]
        ].copy()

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

        pdf_with_hist = pdf.merge(
            daily[
                [
                    "date",
                    "hero_id",
                    "is_post_patch",
                    "hist_hero_games_log",
                    "hist_hero_recent_games_log",
                    "hist_hero_recent_winrate",
                ]
            ],
            on=["date", "hero_id", "is_post_patch"],
            how="left",
        )

        for col in ROW_HISTORY_FEATURES:
            default_value = 0.5 if col.endswith("winrate") else 0.0
            pdf_with_hist[col] = (
                pdf_with_hist[col].fillna(default_value).astype(np.float32)
            )

        self._fit_terminal_tables(pdf)

        match_features = _finalize_match_features(pdf_with_hist)
        return cudf.from_pandas(match_features)

    def transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        if self.hero_stats_ is None:
            raise RuntimeError(
                "PlayerHistoryEncoder must be fitted before transform()."
            )

        pdf = self._prepare_future_rows(matches_df, player_df)

        pdf = pdf.merge(
            self.hero_stats_,
            on=["is_post_patch", "hero_id"],
            how="left",
        )

        pdf["hist_hero_games_log"] = (
            pdf["hist_hero_games_log"].fillna(0.0).astype(np.float32)
        )
        pdf["hist_hero_recent_games_log"] = (
            pdf["hist_hero_recent_games_log"].fillna(0.0).astype(np.float32)
        )
        pdf["hist_hero_recent_winrate"] = (
            pdf["hist_hero_recent_winrate"].fillna(0.5).astype(np.float32)
        )

        match_features = _finalize_match_features(pdf)
        return cudf.from_pandas(match_features)
