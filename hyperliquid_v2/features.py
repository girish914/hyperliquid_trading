from __future__ import annotations

import numpy as np
import pandas as pd


TREND_FAST_WINDOW = 24
TREND_SLOW_WINDOW = 96
REALIZED_VOL_SLOW_WINDOW = 96
RSI_WINDOW = 14
EMA_FAST_WINDOW = 12
EMA_SLOW_WINDOW = 26
MACD_SIGNAL_WINDOW = 9
ATR_WINDOW = 14
BOLLINGER_WINDOW = 20
STOCH_WINDOW = 14
STOCH_SIGNAL_WINDOW = 3
ROC_WINDOW = 12
CCI_WINDOW = 20
MFI_WINDOW = 14
ADX_WINDOW = 14

SCALAR_FEATURE_COLUMNS = [
    "range_log",
    "realized_vol_24",
    "realized_vol_96",
    "trend_log_return_24",
    "trend_log_return_96",
    "volume_zscore_24",
    "rsi_14",
    "ema_gap_12",
    "ema_gap_26",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "atr_ratio_14",
    "bollinger_zscore_20",
    "bollinger_bandwidth_20",
    "stoch_k_14",
    "stoch_d_3",
    "roc_12",
    "cci_20",
    "mfi_14",
    "adx_14",
    "di_spread_14",
    "body_to_range",
    "upper_wick_to_range",
    "lower_wick_to_range",
]


def _rolling_mean_abs_deviation(values: np.ndarray) -> float:
    mean = values.mean()
    return float(np.mean(np.abs(values - mean)))


def build_indicator_frame(candles: pd.DataFrame) -> pd.DataFrame:
    if candles.empty:
        raise ValueError("No candle data available to build features.")

    required_columns = {"c", "h", "l"}
    missing = required_columns.difference(candles.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Expected candle dataframe columns: {missing_list}")

    df = candles.copy()
    close = pd.to_numeric(df["c"], errors="coerce")
    high = pd.to_numeric(df["h"], errors="coerce")
    low = pd.to_numeric(df["l"], errors="coerce")
    open_ = pd.to_numeric(df["o"], errors="coerce") if "o" in df.columns else close
    if "v" in df.columns:
        volume = pd.to_numeric(df["v"], errors="coerce").fillna(0.0)
    else:
        volume = pd.Series(0.0, index=df.index, dtype=float)

    prev_close = close.shift(1)
    price_range = (high - low).replace(0.0, np.nan)

    df["close_log_return"] = np.log(close / prev_close)
    df["range_log"] = np.log(high / low)
    df["realized_vol_24"] = df["close_log_return"].rolling(24, min_periods=24).std()
    df["realized_vol_96"] = df["close_log_return"].rolling(
        REALIZED_VOL_SLOW_WINDOW,
        min_periods=REALIZED_VOL_SLOW_WINDOW,
    ).std()
    df["trend_log_return_24"] = np.log(close / close.shift(TREND_FAST_WINDOW))
    df["trend_log_return_96"] = np.log(close / close.shift(TREND_SLOW_WINDOW))

    volume_mean = volume.rolling(24, min_periods=24).mean()
    volume_std = volume.rolling(24, min_periods=24).std().replace(0.0, np.nan)
    df["volume_zscore_24"] = ((volume - volume_mean) / volume_std).fillna(0.0)

    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1 / RSI_WINDOW, adjust=False, min_periods=RSI_WINDOW).mean()
    avg_loss = losses.ewm(alpha=1 / RSI_WINDOW, adjust=False, min_periods=RSI_WINDOW).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema_fast = close.ewm(span=EMA_FAST_WINDOW, adjust=False, min_periods=EMA_FAST_WINDOW).mean()
    ema_slow = close.ewm(span=EMA_SLOW_WINDOW, adjust=False, min_periods=EMA_SLOW_WINDOW).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(
        span=MACD_SIGNAL_WINDOW,
        adjust=False,
        min_periods=MACD_SIGNAL_WINDOW,
    ).mean()
    close_nonzero = close.replace(0.0, np.nan)
    df["ema_gap_12"] = np.log(close / ema_fast)
    df["ema_gap_26"] = np.log(close / ema_slow)
    df["macd_line"] = macd_line / close_nonzero
    df["macd_signal"] = macd_signal / close_nonzero
    df["macd_hist"] = (macd_line - macd_signal) / close_nonzero

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = true_range.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    df["atr_ratio_14"] = df["atr_14"] / close_nonzero

    bollinger_mean = close.rolling(BOLLINGER_WINDOW, min_periods=BOLLINGER_WINDOW).mean()
    bollinger_std = close.rolling(BOLLINGER_WINDOW, min_periods=BOLLINGER_WINDOW).std().replace(0.0, np.nan)
    df["bollinger_zscore_20"] = ((close - bollinger_mean) / bollinger_std).fillna(0.0)
    df["bollinger_bandwidth_20"] = (
        (4.0 * bollinger_std) / bollinger_mean.replace(0.0, np.nan)
    ).fillna(0.0)

    rolling_high = high.rolling(STOCH_WINDOW, min_periods=STOCH_WINDOW).max()
    rolling_low = low.rolling(STOCH_WINDOW, min_periods=STOCH_WINDOW).min()
    stoch_range = (rolling_high - rolling_low).replace(0.0, np.nan)
    stoch_k = ((close - rolling_low) / stoch_range).fillna(0.5)
    df["stoch_k_14"] = stoch_k
    df["stoch_d_3"] = stoch_k.rolling(STOCH_SIGNAL_WINDOW, min_periods=STOCH_SIGNAL_WINDOW).mean().fillna(0.5)

    df["roc_12"] = close.pct_change(ROC_WINDOW)

    typical_price = (high + low + close) / 3.0
    tp_mean = typical_price.rolling(CCI_WINDOW, min_periods=CCI_WINDOW).mean()
    tp_mean_dev = typical_price.rolling(CCI_WINDOW, min_periods=CCI_WINDOW).apply(
        _rolling_mean_abs_deviation,
        raw=True,
    ).replace(0.0, np.nan)
    df["cci_20"] = ((typical_price - tp_mean) / (0.015 * tp_mean_dev)).fillna(0.0)

    tp_delta = typical_price.diff()
    positive_flow = (typical_price * volume).where(tp_delta > 0, 0.0)
    negative_flow = (typical_price * volume).where(tp_delta < 0, 0.0)
    positive_sum = positive_flow.rolling(MFI_WINDOW, min_periods=MFI_WINDOW).sum()
    negative_sum = negative_flow.rolling(MFI_WINDOW, min_periods=MFI_WINDOW).sum().replace(0.0, np.nan)
    money_ratio = positive_sum / negative_sum
    df["mfi_14"] = (100.0 - (100.0 / (1.0 + money_ratio))).fillna(50.0)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )
    atr_wilder = true_range.ewm(alpha=1 / ADX_WINDOW, adjust=False, min_periods=ADX_WINDOW).mean()
    plus_dm_smoothed = plus_dm.ewm(alpha=1 / ADX_WINDOW, adjust=False, min_periods=ADX_WINDOW).mean()
    minus_dm_smoothed = minus_dm.ewm(alpha=1 / ADX_WINDOW, adjust=False, min_periods=ADX_WINDOW).mean()
    plus_di = 100.0 * plus_dm_smoothed / atr_wilder.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm_smoothed / atr_wilder.replace(0.0, np.nan)
    directional_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / directional_sum
    df["adx_14"] = (dx.ewm(alpha=1 / ADX_WINDOW, adjust=False, min_periods=ADX_WINDOW).mean() / 100.0).fillna(0.0)
    df["di_spread_14"] = ((plus_di - minus_di) / directional_sum).fillna(0.0)

    body = (close - open_).abs()
    upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
    df["body_to_range"] = (body / price_range).clip(lower=0.0).fillna(0.0)
    df["upper_wick_to_range"] = (upper_wick / price_range).clip(lower=0.0).fillna(0.0)
    df["lower_wick_to_range"] = (lower_wick / price_range).clip(lower=0.0).fillna(0.0)

    numeric_cols = ["close_log_return", *SCALAR_FEATURE_COLUMNS]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


def build_feature_frame(
    candles: pd.DataFrame,
    lags: list[int],
) -> tuple[pd.DataFrame, list[str], str]:
    df = build_indicator_frame(candles)

    feature_cols: list[str] = []
    for lag in sorted(set(lags)):
        col = f"close_log_return_lag_{lag}"
        df[col] = df["close_log_return"].shift(lag)
        feature_cols.append(col)

    for name in SCALAR_FEATURE_COLUMNS:
        lagged_name = f"{name}_lag_1"
        df[lagged_name] = df[name].shift(1)
        feature_cols.append(lagged_name)

    target_col = "close_log_return"
    return df, feature_cols, target_col
