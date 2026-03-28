from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import (
    metadata_snapshot,
    simulate_taker_strategy,
    summarize_backtest,
    walk_forward_regression_model,
)
from .config import ResearchConfig, resolve_model_kind, resolve_trade_side
from .data import HyperliquidInfoClient
from .features import build_feature_frame


def run_research_case(
    cfg: ResearchConfig,
    *,
    client: HyperliquidInfoClient | None = None,
    raw_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    client = client or HyperliquidInfoClient(network=cfg.network)
    candles = raw_df
    if candles is None:
        candles = client.fetch_recent_candles(
            coin=cfg.strategy.coin,
            interval=cfg.strategy.interval,
            lookback_candles=cfg.lookback_candles,
        )

    feature_df, feature_cols, target_col = build_feature_frame(
        candles,
        lags=cfg.strategy.feature_lags,
    )
    oos_df, windows = walk_forward_regression_model(
        feature_df,
        feature_cols=feature_cols,
        target_col=target_col,
        cfg=cfg.walk_forward,
        model_cfg=cfg.model,
    )
    sim_df = simulate_taker_strategy(
        oos_df,
        interval=cfg.strategy.interval,
        strategy_cfg=cfg.strategy,
        fee_cfg=cfg.fees,
        prediction_col="y_hat",
        return_col=target_col,
    )
    metrics = summarize_backtest(sim_df, interval=cfg.strategy.interval)

    return {
        "candles": candles,
        "feature_columns": feature_cols,
        "target_column": target_col,
        "oos_df": oos_df,
        "sim_df": sim_df,
        "windows": windows,
        "metrics": metrics,
    }


def _slug_number(value: float | int | None) -> str:
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}".rstrip("0").rstrip(".").replace(".", "p")


def create_case_slug(cfg: ResearchConfig) -> str:
    lag_part = "-".join(str(x) for x in cfg.strategy.feature_lags)
    trade_side = resolve_trade_side(cfg.strategy)
    mode_lookup = {
        "both": "both",
        "long_only": "longonly",
        "short_only": "shortonly",
    }
    neutral = "flat" if cfg.strategy.flat_when_neutral else "hold"

    long_threshold = cfg.strategy.min_signal_abs_long
    short_threshold = cfg.strategy.min_signal_abs_short
    if long_threshold is None:
        long_threshold = cfg.strategy.min_signal_abs
    if short_threshold is None:
        short_threshold = cfg.strategy.min_signal_abs

    if float(long_threshold) == float(short_threshold):
        threshold_tag = f"thr-{_slug_number(float(long_threshold))}"
    else:
        threshold_tag = f"thrl-{_slug_number(float(long_threshold))}_thrs-{_slug_number(float(short_threshold))}"

    trend = cfg.strategy.trend_filter_mode
    volume = cfg.strategy.min_volume_zscore_24
    vol_floor = cfg.strategy.min_realized_vol_24
    vol_cap = cfg.strategy.max_realized_vol_24
    volume_tag = "novz" if volume is None else f"vz-{str(volume).replace('.', 'p')}"
    vol_floor_tag = "novolfloor" if vol_floor is None else f"vmin-{str(vol_floor).replace('.', 'p')}"
    vol_cap_tag = "novolcap" if vol_cap is None else f"vmax-{str(vol_cap).replace('.', 'p')}"

    risk_tags: list[str] = []
    if cfg.strategy.stop_loss_pct is not None:
        risk_tags.append(f"stop-{_slug_number(cfg.strategy.stop_loss_pct)}")
    if cfg.strategy.take_profit_pct is not None:
        risk_tags.append(f"take-{_slug_number(cfg.strategy.take_profit_pct)}")
    if cfg.strategy.max_hold_bars is not None:
        risk_tags.append(f"holdbars-{_slug_number(cfg.strategy.max_hold_bars)}")
    risk_suffix = "" if not risk_tags else "_" + "_".join(risk_tags)

    model_kind = resolve_model_kind(cfg.model)
    return (
        f"{cfg.strategy.coin}_{cfg.strategy.interval}_{model_kind}_lags-{lag_part}"
        f"_{threshold_tag}_{mode_lookup[trade_side]}_{neutral}_trend-{trend}_{volume_tag}_{vol_floor_tag}_{vol_cap_tag}"
        f"{risk_suffix}"
    )


def write_case_artifacts(
    case_dir: str | Path,
    cfg: ResearchConfig,
    result: dict[str, Any],
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(case_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result["candles"].to_csv(out_dir / "candles.csv", index=False)
    result["sim_df"].to_csv(out_dir / "walk_forward_results.csv", index=False)
    (out_dir / "metrics.json").write_text(
        json.dumps(result["metrics"], indent=2),
        encoding="utf-8",
    )
    (out_dir / "model_windows.json").write_text(
        json.dumps(result["windows"], indent=2),
        encoding="utf-8",
    )

    metadata = metadata_snapshot(
        feature_cols=result["feature_columns"],
        strategy_cfg=cfg.strategy,
        fee_cfg=cfg.fees,
        walk_forward_cfg=cfg.walk_forward,
        model_cfg=cfg.model,
    )
    metadata["network"] = cfg.network
    metadata["lookback_candles"] = cfg.lookback_candles
    metadata["target_column"] = result["target_column"]
    if extra_metadata:
        metadata.update(extra_metadata)

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return out_dir
