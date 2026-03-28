from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .backtest import apply_strategy_signals, summarize_backtest
from .config import FeeConfig, ModelConfig, StrategyConfig
from .data import HyperliquidInfoClient, interval_to_hours
from .features import SCALAR_FEATURE_COLUMNS, build_indicator_frame
from .modeling import fit_regressor, predict_regressor

EVENT_PRIORITY = {
    "order_book": 0,
    "bbo": 1,
    "trade": 2,
    "candle": 3,
}


@dataclass
class EventDataConfig:
    network: str = "mainnet"
    coin: str = "BTC"
    interval: str = "1h"
    lookback_candles: int = 3000
    candle_path: str | None = None
    trade_path: str | None = None
    book_path: str | None = None
    bbo_path: str | None = None


@dataclass
class OnlineTrainConfig:
    min_train_candles: int = 400
    train_candles: int = 1500
    retrain_every_candles: int = 1


@dataclass
class EventEngineConfig:
    mode: str = "replay"
    out_dir: str = "hyperliquid_v2/event_output"
    session_name: str = "stream_replay"
    data: EventDataConfig = field(default_factory=EventDataConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    online: OnlineTrainConfig = field(default_factory=OnlineTrainConfig)


@dataclass
class MarketEvent:
    event_type: str
    time: pd.Timestamp
    data: dict[str, Any]


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for key, value in updates.items():
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_event_engine_config(path: str | Path | None = None) -> EventEngineConfig:
    cfg = EventEngineConfig()
    if path is None:
        return cfg
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return _merge_dataclass(cfg, data)


def _to_timestamp(value: Any) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, (int, float, np.integer, np.floating)):
        ts = pd.to_datetime(value, unit="ms", utc=True)
    else:
        ts = pd.to_datetime(value, utc=True)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, str) and not value.strip():
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(num):
        return default
    return num


def _normalize_side(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("b"):
        return "buy"
    if text.startswith("a") or text.startswith("s"):
        return "sell"
    return "unknown"


def _best_bid_ask_from_levels(levels: Any) -> tuple[float | None, float | None, float | None, float | None]:
    if not isinstance(levels, list) or len(levels) != 2:
        return None, None, None, None
    bids = levels[0] if isinstance(levels[0], list) else []
    asks = levels[1] if isinstance(levels[1], list) else []
    best_bid = bids[0] if bids else None
    best_ask = asks[0] if asks else None
    bid_px = _safe_float(best_bid.get("px")) if isinstance(best_bid, dict) else None
    bid_sz = _safe_float(best_bid.get("sz")) if isinstance(best_bid, dict) else None
    ask_px = _safe_float(best_ask.get("px")) if isinstance(best_ask, dict) else None
    ask_sz = _safe_float(best_ask.get("sz")) if isinstance(best_ask, dict) else None
    return bid_px, bid_sz, ask_px, ask_sz


def _normalize_book_payload(payload: dict[str, Any]) -> dict[str, Any]:
    bid_px = payload.get("bid_px")
    bid_sz = payload.get("bid_sz")
    ask_px = payload.get("ask_px")
    ask_sz = payload.get("ask_sz")
    if any(x is None for x in [bid_px, bid_sz, ask_px, ask_sz]) and "levels" in payload:
        bid_px, bid_sz, ask_px, ask_sz = _best_bid_ask_from_levels(payload["levels"])
    return {
        "coin": payload.get("coin") or payload.get("s"),
        "bid_px": _safe_float(bid_px),
        "bid_sz": _safe_float(bid_sz),
        "ask_px": _safe_float(ask_px),
        "ask_sz": _safe_float(ask_sz),
    }


def _parse_ws_message(message: dict[str, Any]) -> list[MarketEvent]:
    channel = message.get("channel")
    payload = message.get("data")
    if channel == "trades" and isinstance(payload, list):
        return [
            MarketEvent(
                event_type="trade",
                time=_to_timestamp(item.get("time")),
                data={
                    "coin": item.get("coin"),
                    "side": _normalize_side(item.get("side")),
                    "px": _safe_float(item.get("px")),
                    "sz": _safe_float(item.get("sz")),
                    "hash": item.get("hash"),
                    "tid": item.get("tid"),
                },
            )
            for item in payload
        ]
    if channel == "candle":
        candles = payload if isinstance(payload, list) else [payload]
        return [
            MarketEvent(
                event_type="candle",
                time=_to_timestamp(item.get("T") or item.get("t")),
                data={
                    "t": _to_timestamp(item.get("t")),
                    "T": _to_timestamp(item.get("T")),
                    "s": item.get("s") or item.get("coin"),
                    "i": item.get("i") or item.get("interval"),
                    "o": _safe_float(item.get("o")),
                    "c": _safe_float(item.get("c")),
                    "h": _safe_float(item.get("h")),
                    "l": _safe_float(item.get("l")),
                    "v": _safe_float(item.get("v")),
                    "n": int(_safe_float(item.get("n"))),
                },
            )
            for item in candles
        ]
    if channel == "l2Book" and isinstance(payload, dict):
        normalized = _normalize_book_payload(payload)
        return [
            MarketEvent(
                event_type="order_book",
                time=_to_timestamp(payload.get("time")),
                data=normalized,
            )
        ]
    if channel == "bbo" and isinstance(payload, dict):
        bbo = payload.get("bbo") or [None, None]
        bid = bbo[0] if len(bbo) > 0 else None
        ask = bbo[1] if len(bbo) > 1 else None
        return [
            MarketEvent(
                event_type="bbo",
                time=_to_timestamp(payload.get("time")),
                data={
                    "coin": payload.get("coin"),
                    "bid_px": _safe_float((bid or {}).get("px")),
                    "bid_sz": _safe_float((bid or {}).get("sz")),
                    "ask_px": _safe_float((ask or {}).get("px")),
                    "ask_sz": _safe_float((ask or {}).get("sz")),
                },
            )
        ]
    return []


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _load_candle_events_from_path(path: Path) -> list[MarketEvent]:
    events: list[MarketEvent] = []
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        for row in df.to_dict(orient="records"):
            events.append(
                MarketEvent(
                    event_type="candle",
                    time=_to_timestamp(row.get("T") or row.get("t")),
                    data={
                        "t": _to_timestamp(row.get("t")),
                        "T": _to_timestamp(row.get("T")),
                        "s": row.get("s"),
                        "i": row.get("i"),
                        "o": _safe_float(row.get("o")),
                        "c": _safe_float(row.get("c")),
                        "h": _safe_float(row.get("h")),
                        "l": _safe_float(row.get("l")),
                        "v": _safe_float(row.get("v")),
                        "n": int(_safe_float(row.get("n"))),
                    },
                )
            )
        return events

    for item in _read_jsonl(path):
        if item.get("channel"):
            events.extend(_parse_ws_message(item))
            continue
        events.append(
            MarketEvent(
                event_type="candle",
                time=_to_timestamp(item.get("T") or item.get("t")),
                data={
                    "t": _to_timestamp(item.get("t")),
                    "T": _to_timestamp(item.get("T")),
                    "s": item.get("s") or item.get("coin"),
                    "i": item.get("i") or item.get("interval"),
                    "o": _safe_float(item.get("o")),
                    "c": _safe_float(item.get("c")),
                    "h": _safe_float(item.get("h")),
                    "l": _safe_float(item.get("l")),
                    "v": _safe_float(item.get("v")),
                    "n": int(_safe_float(item.get("n"))),
                },
            )
        )
    return events


def _load_trade_events_from_path(path: Path) -> list[MarketEvent]:
    events: list[MarketEvent] = []
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        for row in df.to_dict(orient="records"):
            events.append(
                MarketEvent(
                    event_type="trade",
                    time=_to_timestamp(row.get("time")),
                    data={
                        "coin": row.get("coin") or row.get("s"),
                        "side": _normalize_side(row.get("side")),
                        "px": _safe_float(row.get("px")),
                        "sz": _safe_float(row.get("sz")),
                        "hash": row.get("hash"),
                        "tid": row.get("tid"),
                    },
                )
            )
        return events

    for item in _read_jsonl(path):
        if item.get("channel"):
            events.extend(_parse_ws_message(item))
            continue
        events.append(
            MarketEvent(
                event_type="trade",
                time=_to_timestamp(item.get("time")),
                data={
                    "coin": item.get("coin"),
                    "side": _normalize_side(item.get("side")),
                    "px": _safe_float(item.get("px")),
                    "sz": _safe_float(item.get("sz")),
                    "hash": item.get("hash"),
                    "tid": item.get("tid"),
                },
            )
        )
    return events


def _load_book_events_from_path(path: Path, event_type: str) -> list[MarketEvent]:
    events: list[MarketEvent] = []
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        for row in df.to_dict(orient="records"):
            events.append(
                MarketEvent(
                    event_type=event_type,
                    time=_to_timestamp(row.get("time")),
                    data={
                        "coin": row.get("coin") or row.get("s"),
                        "bid_px": _safe_float(row.get("bid_px")),
                        "bid_sz": _safe_float(row.get("bid_sz")),
                        "ask_px": _safe_float(row.get("ask_px")),
                        "ask_sz": _safe_float(row.get("ask_sz")),
                    },
                )
            )
        return events

    for item in _read_jsonl(path):
        if item.get("channel"):
            events.extend(_parse_ws_message(item))
            continue
        normalized = _normalize_book_payload(item)
        events.append(
            MarketEvent(
                event_type=event_type,
                time=_to_timestamp(item.get("time")),
                data=normalized,
            )
        )
    return events


def load_replay_events(cfg: EventDataConfig) -> list[MarketEvent]:
    events: list[MarketEvent] = []
    if cfg.candle_path:
        events.extend(_load_candle_events_from_path(Path(cfg.candle_path)))
    else:
        client = HyperliquidInfoClient(network=cfg.network)
        candles = client.fetch_recent_candles(
            coin=cfg.coin,
            interval=cfg.interval,
            lookback_candles=cfg.lookback_candles,
        )
        for row in candles.to_dict(orient="records"):
            events.append(
                MarketEvent(
                    event_type="candle",
                    time=_to_timestamp(row["T"]),
                    data={
                        "t": _to_timestamp(row["t"]),
                        "T": _to_timestamp(row["T"]),
                        "s": row["s"],
                        "i": row["i"],
                        "o": _safe_float(row["o"]),
                        "c": _safe_float(row["c"]),
                        "h": _safe_float(row["h"]),
                        "l": _safe_float(row["l"]),
                        "v": _safe_float(row.get("v")),
                        "n": int(_safe_float(row.get("n"))),
                    },
                )
            )

    if cfg.trade_path:
        events.extend(_load_trade_events_from_path(Path(cfg.trade_path)))
    if cfg.book_path:
        events.extend(_load_book_events_from_path(Path(cfg.book_path), event_type="order_book"))
    if cfg.bbo_path:
        events.extend(_load_book_events_from_path(Path(cfg.bbo_path), event_type="bbo"))

    return sorted(
        events,
        key=lambda event: (
            int(event.time.value),
            EVENT_PRIORITY.get(event.event_type, 99),
        ),
    )


class IntervalMicrostructureState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.book_count = 0
        self.spread_bps_sum = 0.0
        self.imbalance_sum = 0.0
        self.micro_gap_bps_sum = 0.0
        self.trade_count = 0
        self.trade_volume = 0.0
        self.trade_buy_volume = 0.0
        self.trade_sell_volume = 0.0

    def on_book(self, bid_px: float, bid_sz: float, ask_px: float, ask_sz: float) -> None:
        if bid_px <= 0 or ask_px <= 0 or bid_sz < 0 or ask_sz < 0 or ask_px <= bid_px:
            return
        mid = (bid_px + ask_px) / 2.0
        spread_bps = (ask_px - bid_px) / mid * 10_000.0 if mid else 0.0
        size_total = bid_sz + ask_sz
        imbalance = (bid_sz - ask_sz) / size_total if size_total > 0 else 0.0
        microprice = (
            (ask_px * bid_sz + bid_px * ask_sz) / size_total
            if size_total > 0
            else mid
        )
        micro_gap_bps = (microprice - mid) / mid * 10_000.0 if mid else 0.0

        self.book_count += 1
        self.spread_bps_sum += spread_bps
        self.imbalance_sum += imbalance
        self.micro_gap_bps_sum += micro_gap_bps

    def on_trade(self, side: str, size: float) -> None:
        if size <= 0:
            return
        self.trade_count += 1
        self.trade_volume += size
        if side == "buy":
            self.trade_buy_volume += size
        elif side == "sell":
            self.trade_sell_volume += size

    def snapshot_and_reset(self) -> dict[str, float]:
        total_flow = self.trade_buy_volume + self.trade_sell_volume
        snapshot = {
            "avg_spread_bps": self.spread_bps_sum / self.book_count if self.book_count else 0.0,
            "avg_book_imbalance": self.imbalance_sum / self.book_count if self.book_count else 0.0,
            "avg_microprice_gap_bps": self.micro_gap_bps_sum / self.book_count if self.book_count else 0.0,
            "book_update_count": float(self.book_count),
            "trade_flow_imbalance": (
                (self.trade_buy_volume - self.trade_sell_volume) / total_flow
                if total_flow > 0
                else 0.0
            ),
            "interval_trade_count": float(self.trade_count),
            "interval_trade_volume": float(self.trade_volume),
            "has_book_data": 1.0 if self.book_count else 0.0,
            "has_trade_data": 1.0 if self.trade_count else 0.0,
        }
        self.reset()
        return snapshot


class StreamingFeatureBuilder:
    def __init__(self, feature_lags: list[int], max_candles: int = 5000) -> None:
        self.feature_lags = sorted(set(int(lag) for lag in feature_lags))
        self.max_required_history = max(97, max(self.feature_lags, default=1) + 1)
        self.candles: deque[dict[str, Any]] = deque(maxlen=max_candles)
        self.feature_columns: list[str] = []

    def on_candle(self, candle: dict[str, Any]) -> dict[str, float] | None:
        self.candles.append(candle)
        return self._build_feature_row()

    def _build_feature_row(self) -> dict[str, float] | None:
        if len(self.candles) < self.max_required_history:
            return None

        df = build_indicator_frame(pd.DataFrame(list(self.candles)))
        current = df.iloc[-1]
        row: dict[str, float] = {}
        feature_columns: list[str] = []

        for lag in self.feature_lags:
            name = f"close_log_return_lag_{lag}"
            row[name] = _safe_float(df["close_log_return"].iloc[-lag], default=np.nan)
            feature_columns.append(name)

        for name in SCALAR_FEATURE_COLUMNS:
            lagged_name = f"{name}_lag_1"
            row[lagged_name] = _safe_float(current.get(name), default=np.nan)
            feature_columns.append(lagged_name)

        micro_feature_map = {
            "avg_spread_bps_lag_1": current.get("avg_spread_bps", 0.0),
            "avg_book_imbalance_lag_1": current.get("avg_book_imbalance", 0.0),
            "avg_microprice_gap_bps_lag_1": current.get("avg_microprice_gap_bps", 0.0),
            "trade_flow_imbalance_lag_1": current.get("trade_flow_imbalance", 0.0),
            "interval_trade_count_lag_1": current.get("interval_trade_count", 0.0),
            "interval_trade_volume_lag_1": current.get("interval_trade_volume", 0.0),
            "book_update_count_lag_1": current.get("book_update_count", 0.0),
            "has_book_data_lag_1": current.get("has_book_data", 0.0),
            "has_trade_data_lag_1": current.get("has_trade_data", 0.0),
        }

        for name, value in micro_feature_map.items():
            row[name] = _safe_float(value, default=np.nan)
            feature_columns.append(name)

        if any(np.isnan(row[name]) for name in feature_columns):
            return None

        self.feature_columns = feature_columns
        return row


class StreamingResearchEngine:
    def __init__(self, cfg: EventEngineConfig) -> None:
        self.cfg = cfg
        self.target_column = "close_log_return"
        self.feature_builder = StreamingFeatureBuilder(cfg.strategy.feature_lags)
        self.micro = IntervalMicrostructureState()

        self.model = None
        self.training_rows: list[dict[str, Any]] = []
        self.results: list[dict[str, Any]] = []
        self.pending_interval: dict[str, Any] | None = None

        self.current_position = 0.0
        self.equity = 1.0
        self.equity_peak = 1.0
        self.max_drawdown = 0.0
        self.benchmark_equity = 1.0
        self.benchmark_started = False
        self.labels_since_fit = 0
        self.last_close: float | None = None
        self.trade_count = 0

    def run_replay(self, events: Iterable[MarketEvent]) -> dict[str, Any]:
        for event in events:
            self.on_event(event)
        return self._result_payload()

    def on_event(self, event: MarketEvent) -> None:
        if event.event_type == "trade":
            self.micro.on_trade(
                side=_normalize_side(event.data.get("side")),
                size=_safe_float(event.data.get("sz")),
            )
            return

        if event.event_type in {"order_book", "bbo"}:
            self.micro.on_book(
                bid_px=_safe_float(event.data.get("bid_px")),
                bid_sz=_safe_float(event.data.get("bid_sz")),
                ask_px=_safe_float(event.data.get("ask_px")),
                ask_sz=_safe_float(event.data.get("ask_sz")),
            )
            return

        if event.event_type == "candle":
            self._on_candle(event)

    def _on_candle(self, event: MarketEvent) -> None:
        candle = dict(event.data)
        candle["t"] = _to_timestamp(candle["t"])
        candle["T"] = _to_timestamp(candle["T"])
        micro_snapshot = self.micro.snapshot_and_reset()

        actual_return = np.nan
        if self.last_close is not None and self.last_close > 0 and candle["c"] > 0:
            actual_return = float(np.log(candle["c"] / self.last_close))

        if self.pending_interval is not None and np.isfinite(actual_return):
            self._settle_pending_interval(actual_return=actual_return, candle=candle)

        enriched_candle = {
            **candle,
            **micro_snapshot,
        }
        feature_row = self.feature_builder.on_candle(enriched_candle)
        self.last_close = candle["c"]

        if feature_row is None:
            return

        self._fit_model_if_needed()
        y_hat = float(self._predict(feature_row)) if self.model is not None else float("nan")

        signal_frame = pd.DataFrame([{**feature_row, "y_hat": y_hat}])
        signal_frame = apply_strategy_signals(
            signal_frame,
            strategy_cfg=self.cfg.strategy,
            prediction_col="y_hat",
        )
        raw_signal = _safe_float(signal_frame["raw_signal"].iloc[0])
        signal = _safe_float(signal_frame["signal"].iloc[0])
        tradeable = _safe_float(signal_frame["regime_tradeable"].iloc[0])

        desired_position = signal
        if not self.cfg.strategy.flat_when_neutral and signal == 0.0:
            desired_position = self.current_position

        turnover = abs(desired_position - self.current_position)
        transaction_cost = _trade_cost(self.cfg.fees, turnover=turnover)
        if turnover > 0:
            self.trade_count += 1

        self.pending_interval = {
            **feature_row,
            "feature_time": candle["T"].isoformat(),
            "coin": candle["s"],
            "interval": candle["i"],
            "close_price": candle["c"],
            "y_hat": y_hat,
            "raw_signal": raw_signal,
            "signal": signal,
            "regime_tradeable": tradeable,
            "position": float(desired_position),
            "turnover": float(turnover),
            "transaction_cost": float(transaction_cost),
            "trade_count_cumulative": int(self.trade_count),
        }
        self.current_position = float(desired_position)

    def _predict(self, feature_row: dict[str, Any]) -> float:
        feature_df = pd.DataFrame([feature_row])
        prediction = predict_regressor(self.model, feature_df[self.feature_builder.feature_columns])
        return float(prediction[0])

    def _fit_model_if_needed(self) -> None:
        if not self.feature_builder.feature_columns:
            return
        train_df = pd.DataFrame(self.training_rows)
        if train_df.empty:
            return

        required = self.feature_builder.feature_columns + [self.target_column]
        train_df = train_df.dropna(subset=required)
        min_train = max(1, self.cfg.online.min_train_candles)
        if len(train_df) < min_train:
            return

        if self.model is not None and self.labels_since_fit < max(1, self.cfg.online.retrain_every_candles):
            return

        train_df = train_df.tail(max(1, self.cfg.online.train_candles))
        self.model = fit_regressor(
            train_df[self.feature_builder.feature_columns],
            train_df[self.target_column],
            self.cfg.model,
        )
        self.labels_since_fit = 0

    def _settle_pending_interval(self, actual_return: float, candle: dict[str, Any]) -> None:
        assert self.pending_interval is not None
        settled = dict(self.pending_interval)
        funding_cost = _funding_cost(
            self.cfg.fees,
            position=settled["position"],
            interval=self.cfg.strategy.interval,
        )
        gross_log_return = settled["position"] * actual_return
        net_log_return = gross_log_return - funding_cost - settled["transaction_cost"]

        self.equity *= float(np.exp(net_log_return))
        self.equity_peak = max(self.equity_peak, self.equity)
        drawdown = self.equity / self.equity_peak - 1.0
        self.max_drawdown = min(self.max_drawdown, drawdown)

        benchmark_log_return = actual_return
        if not self.benchmark_started:
            benchmark_log_return -= 2.0 * (self.cfg.fees.taker_bps + self.cfg.fees.slippage_bps) / 10_000.0
            self.benchmark_started = True
        self.benchmark_equity *= float(np.exp(benchmark_log_return))

        settled.update(
            {
                self.target_column: actual_return,
                "gross_log_return": gross_log_return,
                "funding_cost": funding_cost,
                "net_log_return": net_log_return,
                "equity_curve": self.equity,
                "equity_peak": self.equity_peak,
                "drawdown": drawdown,
                "benchmark_long_log_return": benchmark_log_return,
                "benchmark_long_equity_curve": self.benchmark_equity,
                "actual_candle_close": candle["T"].isoformat(),
                "actual_close_price": candle["c"],
            }
        )
        self.results.append(settled)
        self.training_rows.append(
            {
                **{name: settled[name] for name in self.feature_builder.feature_columns},
                self.target_column: actual_return,
            }
        )
        self.labels_since_fit += 1
        self.pending_interval = None

    def _result_payload(self) -> dict[str, Any]:
        results_df = pd.DataFrame(self.results)
        training_df = pd.DataFrame(self.training_rows)
        if results_df.empty:
            metrics: dict[str, Any] = {"rows": 0}
        else:
            metrics = summarize_backtest(results_df, interval=self.cfg.strategy.interval)
            metrics["trade_count"] = int(self.trade_count)
            metrics["trained_rows"] = int(len(training_df))
            metrics["feature_count"] = int(len(self.feature_builder.feature_columns))

        metadata = {
            "feature_columns": self.feature_builder.feature_columns,
            "strategy": asdict(self.cfg.strategy),
            "fees": asdict(self.cfg.fees),
            "model": asdict(self.cfg.model),
            "mode": self.cfg.mode,
            "session_name": self.cfg.session_name,
            "data": asdict(self.cfg.data),
            "online": asdict(self.cfg.online),
            "target_column": self.target_column,
        }

        return {
            "results_df": results_df,
            "training_df": training_df,
            "metrics": metrics,
            "metadata": metadata,
        }


def _trade_cost(fees: FeeConfig, turnover: float) -> float:
    return turnover * (fees.taker_bps + fees.slippage_bps) / 10_000.0


def _funding_cost(fees: FeeConfig, position: float, interval: str) -> float:
    return abs(position) * fees.funding_penalty_bps_per_hour / 10_000.0 * interval_to_hours(interval)


def run_event_engine_case(cfg: EventEngineConfig) -> dict[str, Any]:
    if cfg.mode != "replay":
        raise ValueError("This first event engine version only supports mode='replay'.")
    events = load_replay_events(cfg.data)
    engine = StreamingResearchEngine(cfg)
    return engine.run_replay(events)


def write_event_engine_artifacts(
    run_dir: str | Path,
    cfg: EventEngineConfig,
    result: dict[str, Any],
) -> Path:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result["results_df"].to_csv(out_dir / "stream_results.csv", index=False)
    result["training_df"].to_csv(out_dir / "stream_training_rows.csv", index=False)
    (out_dir / "stream_metrics.json").write_text(
        json.dumps(result["metrics"], indent=2),
        encoding="utf-8",
    )
    (out_dir / "stream_metadata.json").write_text(
        json.dumps(result["metadata"], indent=2),
        encoding="utf-8",
    )
    (out_dir / "event_engine_config.json").write_text(
        json.dumps(asdict(cfg), indent=2),
        encoding="utf-8",
    )
    return out_dir



