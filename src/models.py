from __future__ import annotations
import inspect
from typing import Any, Dict
import numpy as np
from sklearn.metrics import roc_auc_score
from cuml.linear_model import LogisticRegression


def gini_from_auc(auc: float) -> float:
    return 2.0 * auc - 1.0


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    if hasattr(x, "values_host"):
        return x.values_host
    try:
        import cupy as cp

        if isinstance(x, cp.ndarray):
            return cp.asnumpy(x)
    except ImportError:
        pass
    return np.asarray(x)


def _to_cpu_tabular(x: Any):
    if hasattr(x, "to_pandas"):
        return x.to_pandas()
    try:
        import cupy as cp

        if isinstance(x, cp.ndarray):
            return cp.asnumpy(x)
    except ImportError:
        pass
    return x


def compute_binary_metrics(y_true: Any, y_score: Any) -> Dict[str, float]:
    y_true_np = _to_numpy(y_true).astype(np.int32)
    y_score_np = _to_numpy(y_score).astype(np.float64)
    auc = float(roc_auc_score(y_true_np, y_score_np))
    return {"roc_auc": auc, "gini": gini_from_auc(auc)}


def _init_supported(cls, kwargs: Dict[str, Any]):
    sig = inspect.signature(cls.__init__)
    has_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    if has_var_kwargs:
        return cls(**kwargs)

    supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return cls(**supported)


class XgbGpuClassifierAdapter:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y, sample_weight=None):
        y_arr = y
        if hasattr(y, "to_cupy"):
            y_arr = y.to_cupy()
        elif hasattr(y, "values"):
            y_arr = y.values

        if sample_weight is None:
            self.model.fit(X, y_arr)
            return self

        sw = sample_weight
        if hasattr(sample_weight, "to_cupy"):
            sw = sample_weight.to_cupy()
        else:
            sw = _to_numpy(sample_weight).reshape(-1)

        self.model.fit(X, y_arr, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)


class CpuBinaryClassifierAdapter:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y, sample_weight=None):
        X_cpu = _to_cpu_tabular(X)
        y_cpu = _to_numpy(_to_cpu_tabular(y)).reshape(-1)

        if sample_weight is None:
            self.model.fit(X_cpu, y_cpu)
            return self

        sw = _to_numpy(_to_cpu_tabular(sample_weight)).reshape(-1)
        self.model.fit(X_cpu, y_cpu, sample_weight=sw)
        return self

    def predict_proba(self, X):
        X_cpu = _to_cpu_tabular(X)
        return self.model.predict_proba(X_cpu)

    def predict(self, X):
        X_cpu = _to_cpu_tabular(X)
        return self.model.predict(X_cpu)

    def decision_function(self, X):
        if not hasattr(self.model, "decision_function"):
            raise AttributeError("Wrapped model has no decision_function")
        X_cpu = _to_cpu_tabular(X)
        return self.model.decision_function(X_cpu)


def _fit_accepts_sample_weight(fit_fn) -> bool:
    try:
        sig = inspect.signature(fit_fn)
    except (TypeError, ValueError):
        return False
    return "sample_weight" in sig.parameters


def fit_model(model, X, y, sample_weight=None):
    if sample_weight is None:
        model.fit(X, y)
        return model

    if _fit_accepts_sample_weight(model.fit):
        model.fit(X, y, sample_weight=sample_weight)
        return model

    model.fit(X, y)
    return model


def create_logreg(cfg):
    params = {
        "C": cfg.logreg_C,
        "max_iter": cfg.logreg_max_iter,
        "tol": cfg.logreg_tol,
        "solver": cfg.logreg_solver,
        "penalty": cfg.logreg_penalty,
        "l1_ratio": cfg.logreg_l1_ratio,
        "class_weight": cfg.logreg_class_weight,
        "random_state": cfg.random_state,
        "fit_intercept": True,
        "output_type": "cupy",
    }
    return _init_supported(LogisticRegression, params)


def _resolve_gpu_sgd_class():
    candidates = [
        ("cuml.linear_model", "MBSGDClassifier"),
        ("cuml", "MBSGDClassifier"),
    ]
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            return getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
    raise ImportError("GPU SGD classifier not found in installed RAPIDS version.")


def create_gpu_sgd(cfg):
    cls = _resolve_gpu_sgd_class()
    loss = {"log": "log"}.get(cfg.sgd_loss, cfg.sgd_loss)
    params = {
        "alpha": cfg.sgd_alpha,
        "max_iter": cfg.sgd_max_iter,
        "loss": loss,
        "fit_intercept": True,
        "output_type": "cupy",
    }
    return _init_supported(cls, params)


def _resolve_xgb_class():
    candidates = [
        ("xgboost", "XGBClassifier"),
    ]
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            return getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(
        "XGBClassifier not found. Install xgboost to use model_name='xgb'."
    )


def _resolve_lgbm_class():
    candidates = [
        ("lightgbm", "LGBMClassifier"),
    ]
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            return getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(
        "LGBMClassifier not found. Install lightgbm to use model_name='lgbm'."
    )


def create_xgb(cfg):
    cls = _resolve_xgb_class()
    params = {
        "n_estimators": cfg.xgb_n_estimators,
        "max_depth": cfg.xgb_max_depth,
        "learning_rate": cfg.xgb_learning_rate,
        "subsample": cfg.xgb_subsample,
        "colsample_bytree": cfg.xgb_colsample_bytree,
        "min_child_weight": cfg.xgb_min_child_weight,
        "reg_lambda": cfg.xgb_reg_lambda,
        "reg_alpha": cfg.xgb_reg_alpha,
        "gamma": cfg.xgb_gamma,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": cfg.random_state,
        "tree_method": cfg.xgb_tree_method,
        "device": cfg.xgb_device,
        "n_jobs": -1,
    }
    return XgbGpuClassifierAdapter(_init_supported(cls, params))


def create_lgbm(cfg):
    cls = _resolve_lgbm_class()

    num_leaves = cfg.lgb_num_leaves
    if cfg.lgb_max_depth is not None and cfg.lgb_max_depth > 0:
        num_leaves = min(num_leaves, 2**cfg.lgb_max_depth)

    params = {
        "n_estimators": cfg.lgb_n_estimators,
        "learning_rate": cfg.lgb_learning_rate,
        "max_depth": cfg.lgb_max_depth,
        "num_leaves": num_leaves,
        "subsample": cfg.lgb_subsample,
        "colsample_bytree": cfg.lgb_colsample_bytree,
        "min_child_samples": cfg.lgb_min_child_samples,
        "reg_lambda": cfg.lgb_reg_lambda,
        "objective": "binary",
        "random_state": cfg.random_state,
        "n_jobs": cfg.lgb_n_jobs,
        "verbosity": -1,
        "verbose": -1,
        "force_col_wise": True,
        "deterministic": True,
        "min_split_gain": 1e-6,
    }
    return CpuBinaryClassifierAdapter(_init_supported(cls, params))


def create_model(cfg, model_name: str):
    if model_name == "logreg":
        return create_logreg(cfg)
    if model_name == "gpu_sgd":
        return create_gpu_sgd(cfg)
    if model_name == "xgb":
        return create_xgb(cfg)
    if model_name == "lgbm":
        return create_lgbm(cfg)
    raise ValueError(f"Unknown model_name={model_name}")


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if hasattr(proba, "iloc"):
            return proba.iloc[:, 1]
        if hasattr(proba, "shape") and len(proba.shape) == 2:
            return proba[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def predict_proba_binary(model, X):
    score = predict_scores(model, X)
    score_np = _to_numpy(score)

    if score_np.ndim == 2 and score_np.shape[1] == 2:
        return score_np[:, 1].astype(np.float32)

    score_np = score_np.reshape(-1)
    if np.nanmin(score_np) >= 0.0 and np.nanmax(score_np) <= 1.0:
        return score_np.astype(np.float32)

    return (1.0 / (1.0 + np.exp(-score_np))).astype(np.float32)
