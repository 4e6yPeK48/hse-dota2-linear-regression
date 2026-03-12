from pathlib import Path
from typing import Tuple
import cudf
from src.config import RunConfig


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_datasets(
    cfg: RunConfig,
) -> Tuple[cudf.DataFrame, cudf.DataFrame, cudf.DataFrame, cudf.DataFrame]:
    train_matches = cudf.read_csv(cfg.train_matches_path)
    test_matches = cudf.read_csv(cfg.test_matches_path)
    player_df = cudf.read_csv(cfg.player_path)
    heroes_df = cudf.read_csv(cfg.heroes_path)

    train_matches["date"] = cudf.to_datetime(train_matches["date"], format="%Y-%m-%d")
    test_matches["date"] = cudf.to_datetime(test_matches["date"], format="%Y-%m-%d")

    if cfg.target_col in train_matches.columns:
        train_matches[cfg.target_col] = train_matches[cfg.target_col].astype("int8")

    if "avg_mmr" in train_matches.columns:
        train_matches["avg_mmr"] = train_matches["avg_mmr"].astype("float32")
    if "avg_mmr" in test_matches.columns:
        test_matches["avg_mmr"] = test_matches["avg_mmr"].astype("float32")

    train_matches["match_id"] = train_matches["match_id"].astype("int64")
    test_matches["match_id"] = test_matches["match_id"].astype("int64")
    player_df["match_id"] = player_df["match_id"].astype("int64")
    player_df["player_slot"] = player_df["player_slot"].astype("int16")
    player_df["account_id"] = player_df["account_id"].astype("int64")
    player_df["hero_id"] = player_df["hero_id"].astype("int32")
    heroes_df["id"] = heroes_df["id"].astype("int32")

    return train_matches, test_matches, player_df, heroes_df
