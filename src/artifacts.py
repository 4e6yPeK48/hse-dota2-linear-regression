import pickle
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, cast

from src.io import ensure_dir
from src.hashers import stable_json_dumps


def _json_dump(path: Path, payload: Any):
    with path.open("w", encoding="utf-8") as f:
        f.write(stable_json_dumps(payload))


def save_run_artifacts(
    artifacts_root: str,
    run_id: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    oof_df,
    test_pred_df,
    submission_df,
    model_bundle: Any,
    feature_names: List[str],
) -> str:
    run_dir = ensure_dir(Path(artifacts_root) / run_id)

    _json_dump(run_dir / "config.json", config)
    _json_dump(run_dir / "metrics.json", metrics)
    _json_dump(run_dir / "feature_names.json", feature_names)

    oof_df.to_parquet(run_dir / "oof.parquet", index=False)
    test_pred_df.to_parquet(run_dir / "test_pred.parquet", index=False)
    submission_df.to_csv(run_dir / "submission.csv", index=False)

    with (run_dir / "model.pkl").open("wb") as f:
        pickle.dump(model_bundle, cast(BinaryIO, f))

    return str(run_dir)
