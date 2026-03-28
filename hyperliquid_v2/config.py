from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_TRADE_SIDES = {"both", "long_only", "short_only"}
VALID_MODEL_KINDS = {"linear", "mlp", "hist_gb"}


@dataclass
class FeeConfig:
    # Base perp taker fee from Hyperliquid docs is 0.045% as of March 25, 2026.
    taker_bps: float = 4.5
    slippage_bps: float = 1.0
    # Conservative stress penalty. Real funding can help or hurt.
    funding_penalty_bps_per_hour: float = 0.0


@dataclass
class StrategyConfig:
    coin: str = "BTC"
    interval: str = "1h"
    feature_lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6, 12])
    min_signal_abs: float = 0.0002
    min_signal_abs_long: float | None = None
    min_signal_abs_short: float | None = None
    # Legacy compatibility flag. If trade_side is omitted, True means both, False means long_only.
    long_short: bool = True
    # Valid values: both, long_only, short_only. When omitted, derived from long_short.
    trade_side: str | None = None
    flat_when_neutral: bool = True
    # Valid values: none, align_24, align_24_96
    trend_filter_mode: str = "none"
    min_volume_zscore_24: float | None = None
    min_realized_vol_24: float | None = None
    max_realized_vol_24: float | None = None
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    max_hold_bars: int | None = None


@dataclass
class WalkForwardConfig:
    train_candles: int = 1500
    test_candles: int = 250
    step_candles: int = 250


@dataclass
class ModelConfig:
    kind: str = "linear"
    hidden_layer_sizes: list[int] = field(default_factory=lambda: [64, 32])
    activation: str = "relu"
    alpha: float = 0.0005
    learning_rate_init: float = 0.001
    max_iter: int = 400
    random_state: int = 42
    early_stopping: bool = True
    validation_fraction: float = 0.1
    n_iter_no_change: int = 20
    hist_gb_learning_rate: float = 0.05
    hist_gb_max_depth: int | None = 4
    hist_gb_max_leaf_nodes: int = 31
    hist_gb_min_samples_leaf: int = 20
    hist_gb_l2_regularization: float = 0.0


@dataclass
class ResearchConfig:
    network: str = "mainnet"
    lookback_candles: int = 4500
    out_dir: str = "hyperliquid_v2/output"
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SweepConfig:
    network: str = "mainnet"
    lookback_candles: int = 4500
    out_dir: str = "hyperliquid_v2/output"
    coins: list[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL"])
    intervals: list[str] = field(default_factory=lambda: ["15m", "1h", "4h"])
    feature_lag_sets: list[list[int]] = field(
        default_factory=lambda: [[1, 2, 3], [1, 2, 3, 6, 12], [1, 3, 6, 12, 24]]
    )
    min_signal_abs_values: list[float] = field(
        default_factory=lambda: [0.0001, 0.0002, 0.0004]
    )
    # Legacy compatibility. If trade_side_values is empty, True means both and False means long_only.
    long_short_values: list[bool] = field(default_factory=lambda: [True])
    trade_side_values: list[str] = field(default_factory=list)
    flat_when_neutral_values: list[bool] = field(default_factory=lambda: [True, False])
    trend_filter_modes: list[str] = field(
        default_factory=lambda: ["none", "align_24", "align_24_96"]
    )
    min_volume_zscore_24_values: list[float | None] = field(default_factory=lambda: [None])
    min_realized_vol_24_values: list[float | None] = field(default_factory=lambda: [None])
    max_realized_vol_24_values: list[float | None] = field(default_factory=lambda: [None])
    fees: FeeConfig = field(default_factory=FeeConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    top_n_markdown: int = 15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for key, value in updates.items():
        current_value = getattr(instance, key)
        if dataclass_is_instance(current_value) and isinstance(value, dict):
            _merge_dataclass(current_value, value)
        else:
            setattr(instance, key, value)
    return instance


def dataclass_is_instance(value: Any) -> bool:
    return hasattr(value, "__dataclass_fields__")


def resolve_trade_side(strategy: StrategyConfig) -> str:
    trade_side = strategy.trade_side
    if trade_side is None:
        trade_side = "both" if strategy.long_short else "long_only"
    if trade_side not in VALID_TRADE_SIDES:
        raise ValueError(
            f"Invalid trade_side: {trade_side}. Expected one of {sorted(VALID_TRADE_SIDES)}"
        )
    return trade_side


def resolve_model_kind(model: ModelConfig) -> str:
    kind = model.kind
    if kind not in VALID_MODEL_KINDS:
        raise ValueError(
            f"Invalid model kind: {kind}. Expected one of {sorted(VALID_MODEL_KINDS)}"
        )
    return kind


def load_config(path: str | Path | None = None) -> ResearchConfig:
    config = ResearchConfig()
    if path is None:
        return config

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return _merge_dataclass(config, data)


def load_sweep_config(path: str | Path | None = None) -> SweepConfig:
    config = SweepConfig()
    if path is None:
        return config

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return _merge_dataclass(config, data)
