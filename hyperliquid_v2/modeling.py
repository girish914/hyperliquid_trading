from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig, resolve_model_kind


def _build_mlp_regressor(model_cfg: ModelConfig):
    hidden_layers = tuple(int(width) for width in model_cfg.hidden_layer_sizes)
    if not hidden_layers:
        raise ValueError("MLP model requires at least one hidden layer size.")

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation=model_cfg.activation,
        alpha=model_cfg.alpha,
        learning_rate_init=model_cfg.learning_rate_init,
        max_iter=model_cfg.max_iter,
        random_state=model_cfg.random_state,
        early_stopping=model_cfg.early_stopping,
        validation_fraction=model_cfg.validation_fraction,
        n_iter_no_change=model_cfg.n_iter_no_change,
    )
    feature_pipeline = Pipeline(
        [
            ("feature_scaler", StandardScaler()),
            ("mlp", mlp),
        ]
    )
    return TransformedTargetRegressor(
        regressor=feature_pipeline,
        transformer=StandardScaler(),
    )


def _build_hist_gb_regressor(model_cfg: ModelConfig):
    # In this Windows sandbox, the histogram booster fan-out hits permission issues.
    # Use classic gradient boosting here as a stable tree-based, nonlinear fallback.
    booster = GradientBoostingRegressor(
        learning_rate=model_cfg.hist_gb_learning_rate,
        n_estimators=model_cfg.max_iter,
        max_depth=model_cfg.hist_gb_max_depth,
        max_leaf_nodes=model_cfg.hist_gb_max_leaf_nodes,
        min_samples_leaf=model_cfg.hist_gb_min_samples_leaf,
        validation_fraction=model_cfg.validation_fraction,
        n_iter_no_change=model_cfg.n_iter_no_change if model_cfg.early_stopping else None,
        random_state=model_cfg.random_state,
    )
    return TransformedTargetRegressor(
        regressor=booster,
        transformer=StandardScaler(),
    )


def build_regressor(model_cfg: ModelConfig):
    kind = resolve_model_kind(model_cfg)
    if kind == "linear":
        return LinearRegression()
    if kind == "mlp":
        return _build_mlp_regressor(model_cfg)
    if kind == "hist_gb":
        return _build_hist_gb_regressor(model_cfg)
    raise ValueError(f"Unsupported model kind: {kind}")


def fit_regressor(X, y, model_cfg: ModelConfig):
    model = build_regressor(model_cfg)
    model.fit(X, y)
    return model


def predict_regressor(model, X) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float)


def summarize_fitted_model(model, model_cfg: ModelConfig) -> dict[str, Any]:
    kind = resolve_model_kind(model_cfg)
    summary: dict[str, Any] = {"kind": kind}

    if kind == "linear":
        summary.update(
            {
                "coef": model.coef_.tolist(),
                "intercept": float(model.intercept_),
            }
        )
        return summary

    if kind == "mlp":
        regressor = model.regressor_
        mlp = regressor.named_steps["mlp"]
        summary.update(
            {
                "hidden_layer_sizes": list(mlp.hidden_layer_sizes),
                "activation": mlp.activation,
                "alpha": float(mlp.alpha),
                "learning_rate_init": float(mlp.learning_rate_init),
                "max_iter": int(mlp.max_iter),
                "random_state": int(mlp.random_state) if mlp.random_state is not None else None,
                "early_stopping": bool(mlp.early_stopping),
                "validation_fraction": float(mlp.validation_fraction),
                "n_iter_no_change": int(mlp.n_iter_no_change),
                "n_iter": int(getattr(mlp, "n_iter_", 0)),
                "loss": float(getattr(mlp, "loss_", np.nan)),
            }
        )
        return summary

    booster = model.regressor_
    summary.update(
        {
            "estimator_family": "GradientBoostingRegressor",
            "learning_rate": float(booster.learning_rate),
            "n_estimators": int(booster.n_estimators),
            "max_depth": int(booster.max_depth) if booster.max_depth is not None else None,
            "max_leaf_nodes": int(booster.max_leaf_nodes) if booster.max_leaf_nodes is not None else None,
            "min_samples_leaf": int(booster.min_samples_leaf),
            "validation_fraction": float(booster.validation_fraction),
            "n_iter_no_change": int(booster.n_iter_no_change) if booster.n_iter_no_change is not None else None,
            "train_score_last": float(booster.train_score_[-1]) if getattr(booster, "train_score_", None) is not None and len(booster.train_score_) > 0 else np.nan,
        }
    )
    return summary
