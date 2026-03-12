from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from typing import Deque, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import cudf


def _safe_wr(games: float, wins: float, prior: float) -> float:
    return float((wins + prior * 0.5) / (games + prior))


def _safe_log_games(games: float) -> float:
    return float(np.log1p(games))


def _sorted_pairs(hero_ids: Iterable[int]) -> List[Tuple[int, int]]:
    heroes = sorted(int(h) for h in hero_ids)
    return [(a, b) for a, b in combinations(heroes, 2)]


def _cross_pairs(
    radiant_heroes: Iterable[int], dire_heroes: Iterable[int]
) -> List[Tuple[int, int]]:
    rad = sorted(int(h) for h in radiant_heroes)
    dire = sorted(int(h) for h in dire_heroes)
    return [(r, d) for r in rad for d in dire]


def _empty_feature_row(match_id: int) -> Dict[str, float]:
    return {
        "match_id": int(match_id),

        "draft_rel_radiant__syn_long_wr_mean": 0.5,
        "draft_rel_dire__syn_long_wr_mean": 0.5,
        "draft_rel_diff__syn_long_wr_mean": 0.0,

        "draft_rel_radiant__syn_recent_wr_mean": 0.5,
        "draft_rel_dire__syn_recent_wr_mean": 0.5,
        "draft_rel_diff__syn_recent_wr_mean": 0.0,

        "draft_rel_radiant__syn_long_log_games_mean": 0.0,
        "draft_rel_dire__syn_long_log_games_mean": 0.0,
        "draft_rel_diff__syn_long_log_games_mean": 0.0,

        "draft_rel_counter__long_wr_mean": 0.5,
        "draft_rel_counter__recent_wr_mean": 0.5,
        "draft_rel_counter__long_log_games_mean": 0.0,
        "draft_rel_counter__recent_log_games_mean": 0.0,
    }


class DraftRelationEncoder:
    def __init__(
        self,
        prior_strength: float = 20.0,
        recent_window_days: int = 45,
        patch_date: str = "2024-05-23",
    ):
        self.prior_strength = float(prior_strength)
        self.recent_window_days = int(recent_window_days)
        self.patch_date = pd.Timestamp(patch_date).normalize()

        self.long_synergy_stats_: Dict[Tuple[int, int, int], List[float]] | None = None
        self.long_counter_stats_: Dict[Tuple[int, int, int], List[float]] | None = None
        self.recent_synergy_stats_: Dict[Tuple[int, int, int], List[float]] | None = (
            None
        )
        self.recent_counter_stats_: Dict[Tuple[int, int, int], List[float]] | None = (
            None
        )

    def _prepare_train_matches(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()
        joined = picks.merge(
            matches_df[["match_id", "date", "radiant_win"]],
            on="match_id",
            how="inner",
        )
        pdf = joined.to_pandas()
        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)
        pdf["radiant_win"] = pdf["radiant_win"].astype(np.int8)

        grouped = pdf.groupby(["match_id", "date", "radiant_win"], as_index=False).agg(
            radiant_heroes=(
                "hero_id",
                lambda s: sorted(
                    pdf.loc[
                        s.index[pdf.loc[s.index, "is_radiant"] == 1], "hero_id"
                    ].tolist()
                ),
            ),
            dire_heroes=(
                "hero_id",
                lambda s: sorted(
                    pdf.loc[
                        s.index[pdf.loc[s.index, "is_radiant"] == 0], "hero_id"
                    ].tolist()
                ),
            ),
        )
        grouped["is_post_patch"] = (grouped["date"] >= self.patch_date).astype(np.int8)
        grouped = grouped.sort_values(["date", "match_id"]).reset_index(drop=True)
        return grouped

    def _prepare_future_matches(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> pd.DataFrame:
        picks = player_df[["match_id", "player_slot", "hero_id"]].copy()
        joined = picks.merge(
            matches_df[["match_id", "date"]],
            on="match_id",
            how="inner",
        )
        pdf = joined.to_pandas()
        pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()
        pdf["hero_id"] = (
            pd.to_numeric(pdf["hero_id"], errors="coerce").fillna(-1).astype(np.int64)
        )
        pdf["is_radiant"] = (pdf["player_slot"].astype(np.int16) <= 4).astype(np.int8)

        grouped = pdf.groupby(["match_id", "date"], as_index=False).agg(
            radiant_heroes=(
                "hero_id",
                lambda s: sorted(
                    pdf.loc[
                        s.index[pdf.loc[s.index, "is_radiant"] == 1], "hero_id"
                    ].tolist()
                ),
            ),
            dire_heroes=(
                "hero_id",
                lambda s: sorted(
                    pdf.loc[
                        s.index[pdf.loc[s.index, "is_radiant"] == 0], "hero_id"
                    ].tolist()
                ),
            ),
        )
        grouped["is_post_patch"] = (grouped["date"] >= self.patch_date).astype(np.int8)
        grouped = grouped.sort_values(["date", "match_id"]).reset_index(drop=True)
        return grouped

    @staticmethod
    def _add_update(
        stats: Dict[Tuple[int, int, int], List[float]],
        key: Tuple[int, int, int],
        games: float,
        wins: float,
    ) -> None:
        if key not in stats:
            stats[key] = [0.0, 0.0]
        stats[key][0] += games
        stats[key][1] += wins

    @staticmethod
    def _sub_update(
        stats: Dict[Tuple[int, int, int], List[float]],
        key: Tuple[int, int, int],
        games: float,
        wins: float,
    ) -> None:
        if key not in stats:
            return
        stats[key][0] -= games
        stats[key][1] -= wins
        if stats[key][0] <= 0:
            stats.pop(key, None)

    def _compute_match_features(
        self,
        match_id: int,
        is_post_patch: int,
        radiant_heroes: List[int],
        dire_heroes: List[int],
        long_synergy_stats: Dict[Tuple[int, int, int], List[float]],
        long_counter_stats: Dict[Tuple[int, int, int], List[float]],
        recent_synergy_stats: Dict[Tuple[int, int, int], List[float]],
        recent_counter_stats: Dict[Tuple[int, int, int], List[float]],
    ) -> Dict[str, float]:
        out = _empty_feature_row(match_id)
        regime = int(is_post_patch)

        rad_pairs = _sorted_pairs(radiant_heroes)
        dire_pairs = _sorted_pairs(dire_heroes)
        ctr_pairs = _cross_pairs(radiant_heroes, dire_heroes)

        def pair_wr_mean(
            pairs: List[Tuple[int, int]],
            stats: Dict[Tuple[int, int, int], List[float]],
        ) -> Tuple[float, float]:
            wrs = []
            logs = []
            for a, b in pairs:
                games, wins = stats.get((regime, a, b), [0.0, 0.0])
                wrs.append(_safe_wr(games, wins, self.prior_strength))
                logs.append(_safe_log_games(games))
            if not wrs:
                return 0.5, 0.0
            return float(np.mean(wrs)), float(np.mean(logs))

        rad_long_wr, rad_long_log = pair_wr_mean(rad_pairs, long_synergy_stats)
        dire_long_wr, dire_long_log = pair_wr_mean(dire_pairs, long_synergy_stats)

        rad_recent_wr, _ = pair_wr_mean(rad_pairs, recent_synergy_stats)
        dire_recent_wr, _ = pair_wr_mean(dire_pairs, recent_synergy_stats)

        ctr_long_wrs = []
        ctr_long_logs = []
        ctr_recent_wrs = []
        ctr_recent_logs = []

        for r, d in ctr_pairs:
            g_long, w_long = long_counter_stats.get((regime, r, d), [0.0, 0.0])
            ctr_long_wrs.append(_safe_wr(g_long, w_long, self.prior_strength))
            ctr_long_logs.append(_safe_log_games(g_long))

            g_recent, w_recent = recent_counter_stats.get((regime, r, d), [0.0, 0.0])
            ctr_recent_wrs.append(_safe_wr(g_recent, w_recent, self.prior_strength))
            ctr_recent_logs.append(_safe_log_games(g_recent))

        out["draft_rel_radiant__syn_long_wr_mean"] = rad_long_wr
        out["draft_rel_dire__syn_long_wr_mean"] = dire_long_wr
        out["draft_rel_diff__syn_long_wr_mean"] = rad_long_wr - dire_long_wr

        out["draft_rel_radiant__syn_recent_wr_mean"] = rad_recent_wr
        out["draft_rel_dire__syn_recent_wr_mean"] = dire_recent_wr
        out["draft_rel_diff__syn_recent_wr_mean"] = rad_recent_wr - dire_recent_wr

        out["draft_rel_radiant__syn_long_log_games_mean"] = rad_long_log
        out["draft_rel_dire__syn_long_log_games_mean"] = dire_long_log
        out["draft_rel_diff__syn_long_log_games_mean"] = rad_long_log - dire_long_log

        out["draft_rel_counter__long_wr_mean"] = (
            float(np.mean(ctr_long_wrs)) if ctr_long_wrs else 0.5
        )
        out["draft_rel_counter__recent_wr_mean"] = (
            float(np.mean(ctr_recent_wrs)) if ctr_recent_wrs else 0.5
        )
        out["draft_rel_counter__long_log_games_mean"] = (
            float(np.mean(ctr_long_logs)) if ctr_long_logs else 0.0
        )
        out["draft_rel_counter__recent_log_games_mean"] = (
            float(np.mean(ctr_recent_logs)) if ctr_recent_logs else 0.0
        )

        return out

    def _build_day_updates(
        self,
        day_df: pd.DataFrame,
    ) -> Tuple[
        Dict[Tuple[int, int, int], List[float]], Dict[Tuple[int, int, int], List[float]]
    ]:
        day_synergy: Dict[Tuple[int, int, int], List[float]] = {}
        day_counter: Dict[Tuple[int, int, int], List[float]] = {}

        for row in day_df.itertuples(index=False):
            regime = int(row.is_post_patch)
            radiant_win = int(row.radiant_win)

            rad_pairs = _sorted_pairs(row.radiant_heroes)
            dire_pairs = _sorted_pairs(row.dire_heroes)
            ctr_pairs = _cross_pairs(row.radiant_heroes, row.dire_heroes)

            for a, b in rad_pairs:
                self._add_update(day_synergy, (regime, a, b), 1.0, float(radiant_win))
            for a, b in dire_pairs:
                self._add_update(
                    day_synergy, (regime, a, b), 1.0, float(1 - radiant_win)
                )
            for r, d in ctr_pairs:
                self._add_update(day_counter, (regime, r, d), 1.0, float(radiant_win))

        return day_synergy, day_counter

    @staticmethod
    def _merge_updates(
        target: Dict[Tuple[int, int, int], List[float]],
        updates: Dict[Tuple[int, int, int], List[float]],
    ) -> None:
        for key, (games, wins) in updates.items():
            if key not in target:
                target[key] = [0.0, 0.0]
            target[key][0] += games
            target[key][1] += wins

    @staticmethod
    def _remove_updates(
        target: Dict[Tuple[int, int, int], List[float]],
        updates: Dict[Tuple[int, int, int], List[float]],
    ) -> None:
        for key, (games, wins) in updates.items():
            if key not in target:
                continue
            target[key][0] -= games
            target[key][1] -= wins
            if target[key][0] <= 0:
                target.pop(key, None)

    def fit_transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        matches_pdf = self._prepare_train_matches(matches_df, player_df)

        long_synergy: Dict[Tuple[int, int, int], List[float]] = {}
        long_counter: Dict[Tuple[int, int, int], List[float]] = {}
        recent_synergy: Dict[Tuple[int, int, int], List[float]] = {}
        recent_counter: Dict[Tuple[int, int, int], List[float]] = {}

        recent_queue: Deque[
            Tuple[
                pd.Timestamp,
                Dict[Tuple[int, int, int], List[float]],
                Dict[Tuple[int, int, int], List[float]],
            ]
        ] = deque()

        feature_rows: List[Dict[str, float]] = []

        for current_date, day_df in matches_pdf.groupby("date", sort=True):
            for row in day_df.itertuples(index=False):
                feature_rows.append(
                    self._compute_match_features(
                        match_id=row.match_id,
                        is_post_patch=row.is_post_patch,
                        radiant_heroes=row.radiant_heroes,
                        dire_heroes=row.dire_heroes,
                        long_synergy_stats=long_synergy,
                        long_counter_stats=long_counter,
                        recent_synergy_stats=recent_synergy,
                        recent_counter_stats=recent_counter,
                    )
                )

            day_synergy, day_counter = self._build_day_updates(day_df)

            self._merge_updates(long_synergy, day_synergy)
            self._merge_updates(long_counter, day_counter)
            self._merge_updates(recent_synergy, day_synergy)
            self._merge_updates(recent_counter, day_counter)
            recent_queue.append((current_date, day_synergy, day_counter))

            threshold = current_date - pd.Timedelta(days=self.recent_window_days)
            while recent_queue and recent_queue[0][0] <= threshold:
                _, old_synergy, old_counter = recent_queue.popleft()
                self._remove_updates(recent_synergy, old_synergy)
                self._remove_updates(recent_counter, old_counter)

        self.long_synergy_stats_ = long_synergy
        self.long_counter_stats_ = long_counter
        self.recent_synergy_stats_ = recent_synergy
        self.recent_counter_stats_ = recent_counter

        out = (
            pd.DataFrame.from_records(feature_rows)
            .sort_values("match_id")
            .reset_index(drop=True)
        )
        for col in out.columns:
            if col == "match_id":
                out[col] = out[col].astype(np.int64)
            else:
                out[col] = out[col].astype(np.float32)
        return cudf.from_pandas(out)

    def fit(self, matches_df: cudf.DataFrame, player_df: cudf.DataFrame):
        _ = self.fit_transform(matches_df, player_df)
        return self

    def transform(
        self,
        matches_df: cudf.DataFrame,
        player_df: cudf.DataFrame,
    ) -> cudf.DataFrame:
        if any(
            x is None
            for x in [
                self.long_synergy_stats_,
                self.long_counter_stats_,
                self.recent_synergy_stats_,
                self.recent_counter_stats_,
            ]
        ):
            raise RuntimeError(
                "DraftRelationEncoder must be fitted before transform()."
            )

        matches_pdf = self._prepare_future_matches(matches_df, player_df)
        feature_rows: List[Dict[str, float]] = []

        for row in matches_pdf.itertuples(index=False):
            feature_rows.append(
                self._compute_match_features(
                    match_id=row.match_id,
                    is_post_patch=row.is_post_patch,
                    radiant_heroes=row.radiant_heroes,
                    dire_heroes=row.dire_heroes,
                    long_synergy_stats=self.long_synergy_stats_,
                    long_counter_stats=self.long_counter_stats_,
                    recent_synergy_stats=self.recent_synergy_stats_,
                    recent_counter_stats=self.recent_counter_stats_,
                )
            )

        out = (
            pd.DataFrame.from_records(feature_rows)
            .sort_values("match_id")
            .reset_index(drop=True)
        )
        for col in out.columns:
            if col == "match_id":
                out[col] = out[col].astype(np.int64)
            else:
                out[col] = out[col].astype(np.float32)
        return cudf.from_pandas(out)
