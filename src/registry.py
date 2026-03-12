import sqlite3
from pathlib import Path
from typing import Any, Dict
import pandas as pd
from src.io import ensure_dir
from src.hashers import stable_json_dumps

DDL = """
      CREATE TABLE IF NOT EXISTS runs
      (
          run_id         TEXT PRIMARY KEY,
          timestamp      TEXT NOT NULL,
          config_hash    TEXT NOT NULL,
          model_name     TEXT NOT NULL,
          feature_groups TEXT NOT NULL,
          feature_hash   TEXT NOT NULL,
          metrics_json   TEXT NOT NULL,
          mean_gini      REAL,
          std_gini       REAL,
          mean_roc_auc   REAL,
          std_roc_auc    REAL,
          artifacts_dir  TEXT NOT NULL
      );
      """


def init_registry(db_path: str):
    ensure_dir(Path(db_path).parent)
    with sqlite3.connect(db_path) as conn:
        conn.execute(DDL)
        conn.commit()


def log_run(db_path: str, record: Dict[str, Any]):
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
            run_id, timestamp, config_hash, model_name, feature_groups, feature_hash,
            metrics_json, mean_gini, std_gini, mean_roc_auc, std_roc_auc, artifacts_dir ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["run_id"],
                record["timestamp"],
                record["config_hash"],
                record["model_name"],
                stable_json_dumps(record["feature_groups"]),
                record["feature_hash"],
                stable_json_dumps(record["metrics"]),
                record.get("mean_gini"),
                record.get("std_gini"),
                record.get("mean_roc_auc"),
                record.get("std_roc_auc"),
                record["artifacts_dir"],
            ),
        )
        conn.commit()


def fetch_runs(db_path: str, limit: int = 50) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        query = f"""
        SELECT *
        FROM runs ORDER BY timestamp DESC LIMIT {int(limit)}
        """
        return pd.read_sql_query(query, conn)
