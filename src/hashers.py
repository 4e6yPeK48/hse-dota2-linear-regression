import hashlib
import json
from typing import Any, Iterable


def _default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def stable_json_dumps(obj: Any) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=_default,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_config(config: Any) -> str:
    payload = config.to_dict() if hasattr(config, "to_dict") else config
    return sha256_text(stable_json_dumps(payload))


def hash_feature_names(feature_names: Iterable[str]) -> str:
    return sha256_text(stable_json_dumps(list(feature_names)))
