from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from .config import FeeConfig, ModelConfig, StrategyConfig, WalkForwardConfig, resolve_trade_side
from .data import interval_to_hours, periods_per_year
from .modeling import fit_regressor, predict_regressor, summarize_fitted_model

VALID_TREND_FILTER_MODES = {"none", "align_24", "align_24_96"}
VALID_RISK_EXIT_REASONS = {"", "stop_loss", "take_profit", "max_hold"}


def walk_forward_regression_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    cfg: WalkForwardConfig,
    model_cfg: ModelConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    required = feature_cols + [target_col]
    working = df.dropna(subset=required).copy().reset_index(drop=False)

    if len(working) < cfg.train_candles + cfg.test_candles:
        raise ValueError(
            "Not enough rows for walk-forward testing. "
            f"Need at least {cfg.train_candles + cfg.test_candles}, got {len(working)}."
        )

    predictions = pd.Series(np.nan, index=working.index, dtype=float)
    windows: list[dict[str, Any]] = []
    step = cfg.step_candles

    train_end = cfg.train_candles
    while train_end < len(working):
        test_end = min(train_end + cfg.test_candles, len(working))
        train_start = train_end - cfg.train_candles

        X_train = working.loc[train_start:train_end - 1, feature_cols]
        y_train = working.loc[train_start:train_end - 1, target_col]
        X_test = working.loc[train_end:test_end - 1, feature_cols]

        model = fit_regressor(X_train, y_train, model_cfg)
        batch_predictions = predict_regressor(model, X_test)

        target_index = working.index[train_end:test_end]
        unfilled_mask = predictions.loc[target_index].isna().to_numpy()
        if unfilled_mask.any():
            predictions.loc[target_index[unfilled_mask]] = batch_predictions[unfilled_mask]

        model_summary = summarize_fitted_model(model, model_cfg)
        windows.append(
            {
                "train_start": _serialize_time(working.loc[train_start, "t"]),
                "train_end": _serialize_time(working.loc[train_end - 1, "t"]),
                "test_start": _serialize_time(working.loc[train_end, "t"]),
                "test_end": _serialize_time(working.loc[test_end - 1, "t"]),
                **model_summary,
            }
        )

        train_end += step

    oos = working.loc[predictions.notna()].copy().reset_index(drop=True)
    oos["y_hat"] = predictions.loc[predictions.notna()].to_numpy()
    return oos, windows


def walk_forward_linear_regression(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    cfg: WalkForwardConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    return walk_forward_regression_model(
        df,
        feature_cols=feature_cols,
        target_col=target_col,
        cfg=cfg,
        model_cfg=ModelConfig(kind="linear"),
    )


def resolve_signal_thresholds(strategy_cfg: StrategyConfig) -> tuple[float, float]:
    long_threshold = strategy_cfg.min_signal_abs
    short_threshold = strategy_cfg.min_signal_abs

    if strategy_cfg.min_signal_abs_long is not None:
        long_threshold = strategy_cfg.min_signal_abs_long
    if strategy_cfg.min_signal_abs_short is not None:
        short_threshold = strategy_cfg.min_signal_abs_short

    return float(long_threshold), float(short_threshold)


def _validate_strategy_cfg(strategy_cfg: StrategyConfig) -> None:
    long_threshold, short_threshold = resolve_signal_thresholds(strategy_cfg)
    if long_threshold < 0 or short_threshold < 0:
        raise ValueError("Signal thresholds must be non-negative.")
    if strategy_cfg.stop_loss_pct is not None and strategy_cfg.stop_loss_pct <= 0:
        raise ValueError("stop_loss_pct must be positive when set.")
    if strategy_cfg.take_profit_pct is not None and strategy_cfg.take_profit_pct <= 0:
        raise ValueError("take_profit_pct must be positive when set.")
    if strategy_cfg.max_hold_bars is not None and strategy_cfg.max_hold_bars <= 0:
        raise ValueError("max_hold_bars must be a positive integer when set.")


def apply_strategy_signals(
    df: pd.DataFrame,
    strategy_cfg: StrategyConfig,
    prediction_col: str = "y_hat",
) -> pd.DataFrame:
    if strategy_cfg.trend_filter_mode not in VALID_TREND_FILTER_MODES:
        raise ValueError(
            f"Invalid trend_filter_mode: {strategy_cfg.trend_filter_mode}. "
            f"Expected one of {sorted(VALID_TREND_FILTER_MODES)}"
        )

    _validate_strategy_cfg(strategy_cfg)
    long_threshold, short_threshold = resolve_signal_thresholds(strategy_cfg)

    trade_side = resolve_trade_side(strategy_cfg)
    allow_long = trade_side in {"both", "long_only"}
    allow_short = trade_side in {"both", "short_only"}

    result = df.copy()
    raw_signal = np.where(
        result[prediction_col] > long_threshold,
        1.0 if allow_long else 0.0,
        np.where(
            result[prediction_col] < -short_threshold,
            -1.0 if allow_short else 0.0,
            0.0,
        ),
    )

    tradeable = np.ones(len(result), dtype=bool)

    if strategy_cfg.min_realized_vol_24 is not None:
        tradeable &= (
            result["realized_vol_24_lag_1"] >= strategy_cfg.min_realized_vol_24
        ).fillna(False).to_numpy()
    if strategy_cfg.max_realized_vol_24 is not None:
        tradeable &= (
            result["realized_vol_24_lag_1"] <= strategy_cfg.max_realized_vol_24
        ).fillna(False).to_numpy()
    if strategy_cfg.min_volume_zscore_24 is not None:
        if "volume_zscore_24_lag_1" not in result.columns:
            raise ValueError(
                "Strategy requested a volume z-score filter but candle data has no volume z-score column."
            )
        tradeable &= (
            result["volume_zscore_24_lag_1"] >= strategy_cfg.min_volume_zscore_24
        ).fillna(False).to_numpy()

    long_allowed = tradeable.copy()
    short_allowed = tradeable.copy()

    if strategy_cfg.trend_filter_mode == "align_24":
        trend_24 = result["trend_log_return_24_lag_1"]
        long_allowed &= (trend_24 > 0).fillna(False).to_numpy()
        short_allowed &= (trend_24 < 0).fillna(False).to_numpy()
    elif strategy_cfg.trend_filter_mode == "align_24_96":
        trend_24 = result["trend_log_return_24_lag_1"]
        trend_96 = result["trend_log_return_96_lag_1"]
        long_allowed &= ((trend_24 > 0) & (trend_96 > 0)).fillna(False).to_numpy()
        short_allowed &= ((trend_24 < 0) & (trend_96 < 0)).fillna(False).to_numpy()

    filtered_signal = raw_signal.copy()
    filtered_signal = np.where(
        filtered_signal > 0,
        np.where(long_allowed, filtered_signal, 0.0),
        filtered_signal,
    )
    filtered_signal = np.where(
        filtered_signal < 0,
        np.where(short_allowed, filtered_signal, 0.0),
        filtered_signal,
    )

    result["raw_signal"] = raw_signal
    result["signal"] = filtered_signal
    result["regime_tradeable"] = tradeable.astype(float)
    result["long_threshold"] = float(long_threshold)
    result["short_threshold"] = float(short_threshold)
    result["position"] = pd.Series(filtered_signal, index=result.index, dtype=float)
    return result


def simulate_taker_strategy(
    df: pd.DataFrame,
    interval: str,
    strategy_cfg: StrategyConfig,
    fee_cfg: FeeConfig,
    prediction_col: str = "y_hat",
    return_col: str = "close_log_return",
) -> pd.DataFrame:
    if df.empty:
        raise ValueError("No out-of-sample rows to simulate.")

    result = apply_strategy_signals(df, strategy_cfg=strategy_cfg, prediction_col=prediction_col)

    trade_cost = (fee_cfg.taker_bps + fee_cfg.slippage_bps) / 10_000.0
    hourly_funding_cost = fee_cfg.funding_penalty_bps_per_hour / 10_000.0
    interval_hours = interval_to_hours(interval)

    current_position = 0.0
    active_trade_id = 0
    trade_id_counter = 0
    bars_in_trade = 0
    trade_cum_gross_log_return = 0.0

    desired_positions: list[float] = []
    positions: list[float] = []
    turnovers: list[float] = []
    transaction_costs: list[float] = []
    funding_costs: list[float] = []
    gross_log_returns: list[float] = []
    net_log_returns: list[float] = []
    trade_ids: list[int] = []
    trade_bars: list[int] = []
    trade_cum_simple_returns: list[float] = []
    risk_exit_reasons: list[str] = []
    risk_exit_triggered: list[float] = []

    for _, row in result.iterrows():
        signal = float(row["signal"])
        bar_return = float(row[return_col])

        if signal != 0.0:
            desired_position = signal
        elif strategy_cfg.flat_when_neutral:
            desired_position = 0.0
        else:
            desired_position = current_position

        desired_position = float(desired_position)
        previous_position = current_position
        opening_new_trade = desired_position != 0.0 and desired_position != previous_position

        if opening_new_trade:
            trade_id_counter += 1
            active_trade_id = trade_id_counter
            bars_in_trade = 0
            trade_cum_gross_log_return = 0.0
        elif desired_position == 0.0:
            active_trade_id = 0
            bars_in_trade = 0
            trade_cum_gross_log_return = 0.0

        turnover = abs(desired_position - previous_position)
        transaction_cost = turnover * trade_cost
        funding_cost = abs(desired_position) * hourly_funding_cost * interval_hours
        gross_log_return = desired_position * bar_return

        trade_bar = 0
        trade_cum_simple_return = 0.0
        risk_exit_reason = ""

        if desired_position != 0.0:
            bars_in_trade += 1
            trade_cum_gross_log_return += gross_log_return
            trade_bar = bars_in_trade
            trade_cum_simple_return = float(np.exp(trade_cum_gross_log_return) - 1.0)

            if (
                strategy_cfg.stop_loss_pct is not None
                and trade_cum_simple_return <= -float(strategy_cfg.stop_loss_pct)
            ):
                risk_exit_reason = "stop_loss"
            elif (
                strategy_cfg.take_profit_pct is not None
                and trade_cum_simple_return >= float(strategy_cfg.take_profit_pct)
            ):
                risk_exit_reason = "take_profit"
            elif (
                strategy_cfg.max_hold_bars is not None
                and bars_in_trade >= int(strategy_cfg.max_hold_bars)
            ):
                risk_exit_reason = "max_hold"

        net_log_return = gross_log_return - transaction_cost - funding_cost

        desired_positions.append(desired_position)
        positions.append(desired_position)
        turnovers.append(turnover)
        transaction_costs.append(transaction_cost)
        funding_costs.append(funding_cost)
        gross_log_returns.append(gross_log_return)
        net_log_returns.append(net_log_return)
        trade_ids.append(active_trade_id if desired_position != 0.0 else 0)
        trade_bars.append(trade_bar)
        trade_cum_simple_returns.append(trade_cum_simple_return)
        risk_exit_reasons.append(risk_exit_reason)
        risk_exit_triggered.append(1.0 if risk_exit_reason else 0.0)

        if desired_position == 0.0 or risk_exit_reason:
            current_position = 0.0
            active_trade_id = 0
            bars_in_trade = 0
            trade_cum_gross_log_return = 0.0
        else:
            current_position = desired_position

    result["desired_position"] = desired_positions
    result["position"] = positions
    result["turnover"] = turnovers
    result["transaction_cost"] = transaction_costs
    result["funding_cost"] = funding_costs
    result["gross_log_return"] = gross_log_returns
    result["net_log_return"] = net_log_returns
    result["trade_id"] = trade_ids
    result["trade_bar"] = trade_bars
    result["trade_cum_return"] = trade_cum_simple_returns
    result["risk_exit_reason"] = risk_exit_reasons
    result["risk_exit_triggered"] = risk_exit_triggered
    result["equity_curve"] = np.exp(result["net_log_return"].cumsum())
    result["equity_peak"] = result["equity_curve"].cummax()
    result["drawdown"] = result["equity_curve"] / result["equity_peak"] - 1.0

    benchmark_cost = trade_cost * 2.0
    benchmark_log_return = result[return_col].copy()
    if not benchmark_log_return.empty:
        benchmark_log_return.iloc[0] -= benchmark_cost
    result["benchmark_long_log_return"] = benchmark_log_return
    result["benchmark_long_equity_curve"] = np.exp(result["benchmark_long_log_return"].cumsum())
    return result


def summarize_backtest(df: pd.DataFrame, interval: str) -> dict[str, Any]:
    if df.empty:
        raise ValueError("No simulated rows to summarize.")

    active_mask = df["position"] != 0
    net_returns = df["net_log_return"]
    annualizer = periods_per_year(interval)
    mean_ret = float(net_returns.mean())
    std_ret = float(net_returns.std(ddof=0))

    sharpe = 0.0
    if std_ret > 0:
        sharpe = mean_ret / std_ret * np.sqrt(annualizer)

    avg_holding_periods = 0.0
    median_holding_periods = 0.0
    if active_mask.any():
        segments = (df["position"] != df["position"].shift()).cumsum()
        active_runs = df.loc[active_mask].groupby(segments).size()
        avg_holding_periods = float(active_runs.mean())
        median_holding_periods = float(active_runs.median())

    previous_position = df["position"].shift(fill_value=0.0)
    next_position = df["position"].shift(-1)
    entry_count = int(((df["position"] != 0) & (df["position"] != previous_position)).sum())
    completed_exit_count = int(
        ((df["position"] != 0) & next_position.notna() & (next_position != df["position"])).sum()
    )
    open_trade_count = int(df["position"].iloc[-1] != 0)

    market_total_return = float(df["benchmark_long_equity_curve"].iloc[-1] - 1.0)
    total_return = float(df["equity_curve"].iloc[-1] - 1.0)
    risk_reasons = df["risk_exit_reason"].astype(str) if "risk_exit_reason" in df.columns else pd.Series([], dtype=str)

    metrics = {
        "rows": int(len(df)),
        "active_rows": int(active_mask.sum()),
        "active_ratio": float(active_mask.mean()),
        "tradeable_ratio": float(df["regime_tradeable"].mean()),
        "position_changes": int((df["turnover"] > 0).sum()),
        "entries": entry_count,
        "completed_exits": completed_exit_count,
        "open_trade_count": open_trade_count,
        "closed_trade_count": max(0, entry_count - open_trade_count),
        "notional_turnover": float(df["turnover"].sum()),
        "hit_rate_active_periods": float(
            (df.loc[active_mask, "gross_log_return"] > 0).mean()
        )
        if active_mask.any()
        else 0.0,
        "avg_holding_periods": avg_holding_periods,
        "median_holding_periods": median_holding_periods,
        "mean_prediction": float(df["y_hat"].mean()),
        "mean_abs_prediction": float(df["y_hat"].abs().mean()),
        "total_return": total_return,
        "market_total_return": market_total_return,
        "excess_return_vs_market": total_return - market_total_return,
        "annualized_return": float(np.exp(mean_ret * annualizer) - 1.0),
        "annualized_volatility": float(std_ret * np.sqrt(annualizer)),
        "sharpe_like": float(sharpe),
        "max_drawdown": float(df["drawdown"].min()),
        "avg_transaction_cost": float(df["transaction_cost"].mean()),
        "avg_funding_cost": float(df["funding_cost"].mean()),
        "stop_loss_exit_count": int((risk_reasons == "stop_loss").sum()),
        "take_profit_exit_count": int((risk_reasons == "take_profit").sum()),
        "max_hold_exit_count": int((risk_reasons == "max_hold").sum()),
    }
    return metrics


def metadata_snapshot(
    feature_cols: list[str],
    strategy_cfg: StrategyConfig,
    fee_cfg: FeeConfig,
    walk_forward_cfg: WalkForwardConfig,
    model_cfg: ModelConfig,
) -> dict[str, Any]:
    return {
        "feature_columns": feature_cols,
        "strategy": asdict(strategy_cfg),
        "resolved_trade_side": resolve_trade_side(strategy_cfg),
        "resolved_long_threshold": resolve_signal_thresholds(strategy_cfg)[0],
        "resolved_short_threshold": resolve_signal_thresholds(strategy_cfg)[1],
        "fees": asdict(fee_cfg),
        "walk_forward": asdict(walk_forward_cfg),
        "model": asdict(model_cfg),
    }


def _serialize_time(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)
