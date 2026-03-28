from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import apply_strategy_signals
from .config import FeeConfig, ModelConfig, StrategyConfig, WalkForwardConfig
from .data import HyperliquidInfoClient, interval_to_hours
from .features import build_feature_frame
from .modeling import fit_regressor, predict_regressor


@dataclass
class PaperCandidateConfig:
    name: str
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lookback_candles: int | None = None


@dataclass
class PaperConfig:
    network: str = "mainnet"
    lookback_candles: int = 3000
    out_dir: str = "hyperliquid_v2/paper_output"
    session_name: str = "top_candidates"
    poll_seconds: int = 60
    backfill_candles: int = 60
    candidates: list[PaperCandidateConfig] = field(default_factory=list)


@dataclass
class CandidateRuntimeState:
    name: str
    coin: str
    interval: str
    current_position: float = 0.0
    equity: float = 1.0
    benchmark_equity: float = 1.0
    equity_peak: float = 1.0
    max_drawdown: float = 0.0
    processed_candles: int = 0
    active_candles: int = 0
    trade_count: int = 0
    last_processed_close: str | None = None
    last_prediction: float | None = None
    last_signal: float = 0.0
    last_raw_signal: float = 0.0
    last_tradeable: bool = False
    last_turnover: float = 0.0
    last_actual_return: float | None = None
    last_net_log_return: float | None = None
    last_trade_cost: float = 0.0
    last_funding_cost: float = 0.0
    last_decision_time: str | None = None
    status: str = "idle"


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for key, value in updates.items():
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_paper_config(path: str | Path) -> PaperConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cfg = PaperConfig()

    for key in ["network", "lookback_candles", "out_dir", "session_name", "poll_seconds", "backfill_candles"]:
        if key in data:
            setattr(cfg, key, data[key])

    candidates: list[PaperCandidateConfig] = []
    for item in data.get("candidates", []):
        candidate = PaperCandidateConfig(name=item["name"])
        if "strategy" in item:
            _merge_dataclass(candidate.strategy, item["strategy"])
        if "fees" in item:
            _merge_dataclass(candidate.fees, item["fees"])
        if "walk_forward" in item:
            _merge_dataclass(candidate.walk_forward, item["walk_forward"])
        if "model" in item:
            _merge_dataclass(candidate.model, item["model"])
        if "lookback_candles" in item:
            candidate.lookback_candles = item["lookback_candles"]
        candidates.append(candidate)

    if not candidates:
        raise ValueError("Paper config must contain at least one candidate.")

    names = [candidate.name for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError("Paper candidate names must be unique.")

    cfg.candidates = candidates
    return cfg


def run_paper_trader(
    cfg: PaperConfig,
    *,
    iterations: int = 1,
    run_forever: bool = False,
    poll_seconds_override: int | None = None,
) -> Path:
    session_dir = Path(cfg.out_dir) / cfg.session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(session_dir, cfg)

    loop_count = 0
    while True:
        summary = run_paper_once(cfg, session_dir=session_dir)
        loop_count += 1
        print(summary)

        if not run_forever and loop_count >= iterations:
            return session_dir

        sleep_seconds = poll_seconds_override if poll_seconds_override is not None else cfg.poll_seconds
        time.sleep(max(1, sleep_seconds))


def run_paper_once(cfg: PaperConfig, *, session_dir: Path | None = None) -> str:
    session_dir = session_dir or (Path(cfg.out_dir) / cfg.session_name)
    session_dir.mkdir(parents=True, exist_ok=True)

    client = HyperliquidInfoClient(network=cfg.network)
    states = _load_states(session_dir=session_dir, cfg=cfg)
    journal_rows: list[dict[str, Any]] = []

    grouped: dict[tuple[str, str], list[PaperCandidateConfig]] = {}
    for candidate in cfg.candidates:
        grouped.setdefault((candidate.strategy.coin, candidate.strategy.interval), []).append(candidate)

    now = datetime.now(timezone.utc)
    for (coin, interval), group_candidates in grouped.items():
        lookback = max(candidate.lookback_candles or cfg.lookback_candles for candidate in group_candidates)
        candles = client.fetch_recent_candles(coin=coin, interval=interval, lookback_candles=lookback)
        closed = candles.copy()
        closed = closed.loc[closed["T"] <= pd.Timestamp(now)].copy().reset_index(drop=True)
        if len(closed) < 2:
            continue
        closed["close_log_return"] = np.log(closed["c"] / closed["c"].shift(1))

        for candidate in group_candidates:
            state = states[candidate.name]
            journal_rows.extend(_process_candidate(candidate, state, closed, cfg.backfill_candles))

    _save_states(session_dir=session_dir, states=states)
    _append_journal_rows(session_dir=session_dir, rows=journal_rows)
    _write_dashboard(session_dir=session_dir, cfg=cfg, states=states)

    changed = len(journal_rows)
    ready = sum(1 for state in states.values() if state.last_processed_close)
    return f"Paper cycle complete: {changed} journal rows, {ready}/{len(states)} candidates initialized."


def show_paper_status(session_dir: str | Path, *, recent_limit: int = 8) -> str:
    session_path = Path(session_dir)
    if not session_path.exists():
        raise FileNotFoundError(f"Paper session not found: {session_path}")

    state_path = session_path / "candidate_states.csv"
    journal_path = session_path / "decision_journal.csv"
    state_df = pd.read_csv(state_path) if state_path.exists() else pd.DataFrame()
    journal_df = pd.read_csv(journal_path) if journal_path.exists() else pd.DataFrame()
    snapshot_updated = _file_mtime_iso(state_path) if state_path.exists() else None
    return _render_terminal_status(
        session_path,
        state_df,
        journal_df,
        recent_limit=recent_limit,
        snapshot_updated=snapshot_updated,
    )


def tail_paper_status(
    session_dir: str | Path,
    *,
    refresh_seconds: int = 10,
    recent_limit: int = 8,
    iterations: int | None = None,
) -> None:
    session_path = Path(session_dir)
    loop_count = 0
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(show_paper_status(session_path, recent_limit=recent_limit))
            print("")
            print(f"Refreshing every {max(1, refresh_seconds)}s. Press Ctrl+C to stop.")
            loop_count += 1
            if iterations is not None and loop_count >= iterations:
                return
            time.sleep(max(1, refresh_seconds))
    except KeyboardInterrupt:
        print("\nStopped paper monitor.")


def _process_candidate(
    candidate: PaperCandidateConfig,
    state: CandidateRuntimeState,
    closed: pd.DataFrame,
    backfill_candles: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if state.last_processed_close is None:
        bootstrap_idx = max(0, len(closed) - backfill_candles - 1)
        bootstrap_rows = _bootstrap_candidate(candidate, state, closed, bootstrap_idx)
        rows.extend(bootstrap_rows)

    if state.last_processed_close is None:
        return rows

    processed_close = pd.Timestamp(state.last_processed_close)
    pending_indices = closed.index[closed["T"] > processed_close].tolist()
    for idx in pending_indices:
        rows.append(_settle_and_rebalance(candidate, state, closed, idx))

    return rows


def _bootstrap_candidate(
    candidate: PaperCandidateConfig,
    state: CandidateRuntimeState,
    closed: pd.DataFrame,
    bootstrap_idx: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(bootstrap_idx, len(closed) - 1):
        history = closed.iloc[: idx + 1].copy()
        decision = _compute_next_decision(candidate, history, previous_position=state.current_position)
        if decision["ok"]:
            trade_cost = _trade_cost(candidate.fees, turnover=abs(decision["desired_position"] - state.current_position))
            if trade_cost:
                state.equity *= float(np.exp(-trade_cost))
                state.equity_peak = max(state.equity_peak, state.equity)
                state.max_drawdown = min(state.max_drawdown, state.equity / state.equity_peak - 1.0)
                if abs(decision["desired_position"] - state.current_position) > 0:
                    state.trade_count += 1
            state.current_position = decision["desired_position"]
            state.last_processed_close = history.iloc[-1]["T"].isoformat()
            state.last_prediction = decision["y_hat"]
            state.last_signal = decision["signal"]
            state.last_raw_signal = decision["raw_signal"]
            state.last_tradeable = decision["tradeable"]
            state.last_turnover = abs(decision["desired_position"] - 0.0)
            state.last_trade_cost = trade_cost
            state.last_funding_cost = 0.0
            state.last_net_log_return = -trade_cost
            state.last_decision_time = _utc_now_iso()
            state.status = "tracking"
            rows.append(
                {
                    "event": "bootstrap",
                    "processed_at": _utc_now_iso(),
                    "candidate": candidate.name,
                    "coin": candidate.strategy.coin,
                    "interval": candidate.strategy.interval,
                    "candle_close": state.last_processed_close,
                    "actual_return": None,
                    "prev_position": 0.0,
                    "new_position": state.current_position,
                    "raw_signal": decision["raw_signal"],
                    "signal": decision["signal"],
                    "tradeable": decision["tradeable"],
                    "y_hat": decision["y_hat"],
                    "turnover": abs(state.current_position),
                    "trade_cost": trade_cost,
                    "funding_cost": 0.0,
                    "gross_log_return": 0.0,
                    "net_log_return": -trade_cost,
                    "equity": state.equity,
                    "benchmark_equity": state.benchmark_equity,
                    "status": state.status,
                    "note": "initialized paper position for next candle",
                }
            )
            break
        state.status = f"bootstrap_waiting: {decision['error']}"
    return rows


def _settle_and_rebalance(
    candidate: PaperCandidateConfig,
    state: CandidateRuntimeState,
    closed: pd.DataFrame,
    idx: int,
) -> dict[str, Any]:
    row = closed.iloc[idx]
    prev_position = state.current_position
    actual_return = float(row["close_log_return"])
    gross_log_return = prev_position * actual_return if pd.notna(actual_return) else 0.0
    funding_cost = _funding_cost(candidate.fees, prev_position, candidate.strategy.interval)

    state.equity *= float(np.exp(gross_log_return - funding_cost))
    state.benchmark_equity *= float(np.exp(actual_return))
    state.processed_candles += 1
    if prev_position != 0:
        state.active_candles += 1

    history = closed.iloc[: idx + 1].copy()
    decision = _compute_next_decision(candidate, history, previous_position=prev_position)
    if not decision["ok"]:
        desired_position = 0.0
        raw_signal = 0.0
        signal = 0.0
        tradeable = False
        y_hat = None
        note = decision["error"]
        state.status = f"decision_error: {decision['error']}"
    else:
        desired_position = decision["desired_position"]
        raw_signal = decision["raw_signal"]
        signal = decision["signal"]
        tradeable = decision["tradeable"]
        y_hat = decision["y_hat"]
        note = "ok"
        state.status = "tracking"

    turnover = abs(desired_position - prev_position)
    trade_cost = _trade_cost(candidate.fees, turnover=turnover)
    state.equity *= float(np.exp(-trade_cost))
    if turnover > 0:
        state.trade_count += 1

    state.current_position = desired_position
    state.last_processed_close = row["T"].isoformat()
    state.last_prediction = y_hat
    state.last_signal = signal
    state.last_raw_signal = raw_signal
    state.last_tradeable = tradeable
    state.last_turnover = turnover
    state.last_actual_return = actual_return
    state.last_trade_cost = trade_cost
    state.last_funding_cost = funding_cost
    state.last_net_log_return = gross_log_return - funding_cost - trade_cost
    state.last_decision_time = _utc_now_iso()
    state.equity_peak = max(state.equity_peak, state.equity)
    state.max_drawdown = min(state.max_drawdown, state.equity / state.equity_peak - 1.0)

    return {
        "event": "rebalance",
        "processed_at": _utc_now_iso(),
        "candidate": candidate.name,
        "coin": candidate.strategy.coin,
        "interval": candidate.strategy.interval,
        "candle_close": state.last_processed_close,
        "actual_return": actual_return,
        "prev_position": prev_position,
        "new_position": desired_position,
        "raw_signal": raw_signal,
        "signal": signal,
        "tradeable": tradeable,
        "y_hat": y_hat,
        "turnover": turnover,
        "trade_cost": trade_cost,
        "funding_cost": funding_cost,
        "gross_log_return": gross_log_return,
        "net_log_return": state.last_net_log_return,
        "equity": state.equity,
        "benchmark_equity": state.benchmark_equity,
        "status": state.status,
        "note": note,
    }


def _compute_next_decision(
    candidate: PaperCandidateConfig,
    candles: pd.DataFrame,
    previous_position: float,
) -> dict[str, Any]:
    try:
        feature_df, feature_cols, target_col = build_feature_frame(candles, candidate.strategy.feature_lags)
        required = feature_cols + [target_col]
        training_df = feature_df.dropna(subset=required).copy()
        if len(training_df) < candidate.walk_forward.train_candles:
            raise ValueError(
                f"need {candidate.walk_forward.train_candles} train rows, got {len(training_df)}"
            )
        training_df = training_df.tail(candidate.walk_forward.train_candles)

        next_row = _build_next_feature_row(feature_df, candidate.strategy)
        model = fit_regressor(training_df[feature_cols], training_df[target_col], candidate.model)
        y_hat = float(predict_regressor(model, next_row[feature_cols])[0])
        next_row["y_hat"] = y_hat
        signal_frame = apply_strategy_signals(next_row, strategy_cfg=candidate.strategy, prediction_col="y_hat")

        raw_signal = float(signal_frame["raw_signal"].iloc[0])
        signal = float(signal_frame["signal"].iloc[0])
        tradeable = bool(signal_frame["regime_tradeable"].iloc[0])
        desired_position = signal
        if not candidate.strategy.flat_when_neutral and signal == 0.0:
            desired_position = previous_position

        return {
            "ok": True,
            "y_hat": y_hat,
            "raw_signal": raw_signal,
            "signal": signal,
            "tradeable": tradeable,
            "desired_position": float(desired_position),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "y_hat": None,
            "raw_signal": 0.0,
            "signal": 0.0,
            "tradeable": False,
            "desired_position": 0.0,
            "error": str(exc),
        }


def _build_next_feature_row(feature_df: pd.DataFrame, strategy: StrategyConfig) -> pd.DataFrame:
    max_lag = max(strategy.feature_lags)
    if len(feature_df) < max_lag:
        raise ValueError(f"need at least {max_lag} rows to build next-step features")

    row: dict[str, float] = {}
    for lag in sorted(set(strategy.feature_lags)):
        row[f"close_log_return_lag_{lag}"] = float(feature_df["close_log_return"].iloc[-lag])

    row["range_log_lag_1"] = float(feature_df["range_log"].iloc[-1])
    row["realized_vol_24_lag_1"] = float(feature_df["realized_vol_24"].iloc[-1])
    row["trend_log_return_24_lag_1"] = float(feature_df["trend_log_return_24"].iloc[-1])
    row["trend_log_return_96_lag_1"] = float(feature_df["trend_log_return_96"].iloc[-1])
    if "volume_zscore_24" in feature_df.columns:
        row["volume_zscore_24_lag_1"] = float(feature_df["volume_zscore_24"].iloc[-1])

    next_row = pd.DataFrame([row])
    if next_row.isna().any(axis=None):
        bad_cols = next_row.columns[next_row.isna().any()].tolist()
        raise ValueError(f"next-step feature row contains NaNs in {bad_cols}")
    return next_row


def _trade_cost(fees: FeeConfig, turnover: float) -> float:
    return turnover * (fees.taker_bps + fees.slippage_bps) / 10_000.0


def _funding_cost(fees: FeeConfig, position: float, interval: str) -> float:
    hourly_rate = fees.funding_penalty_bps_per_hour / 10_000.0
    return abs(position) * hourly_rate * interval_to_hours(interval)


def _state_table(states: dict[str, CandidateRuntimeState]) -> pd.DataFrame:
    rows = []
    for state in states.values():
        active_ratio = state.active_candles / state.processed_candles if state.processed_candles else 0.0
        rows.append(
            {
                "candidate": state.name,
                "coin": state.coin,
                "interval": state.interval,
                "position": state.current_position,
                "paper_return": state.equity - 1.0,
                "benchmark_return": state.benchmark_equity - 1.0,
                "alpha_vs_benchmark": state.equity - state.benchmark_equity,
                "processed_candles": state.processed_candles,
                "active_ratio": active_ratio,
                "trade_count": state.trade_count,
                "max_drawdown": state.max_drawdown,
                "last_prediction": state.last_prediction,
                "last_signal": state.last_signal,
                "last_tradeable": state.last_tradeable,
                "last_processed_close": state.last_processed_close,
                "status": state.status,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["paper_return", "alpha_vs_benchmark"], ascending=[False, False]).reset_index(drop=True)
    return df


def _render_terminal_status(
    session_dir: Path,
    state_df: pd.DataFrame,
    journal_df: pd.DataFrame,
    *,
    recent_limit: int,
    snapshot_updated: str | None,
) -> str:
    lines = [f"Paper session: {session_dir}"]
    if snapshot_updated:
        lines.append(f"Snapshot updated (UTC): {snapshot_updated}")
    else:
        lines.append(f"Status checked (UTC): {_utc_now_iso()}")

    if state_df.empty:
        lines.append("No candidate state snapshot found yet.")
        return "\n".join(lines)

    total_trades = int(state_df["trade_count"].sum()) if "trade_count" in state_df.columns else 0
    active_candidates = int((state_df["position"] != 0).sum()) if "position" in state_df.columns else 0
    profitable_candidates = int((state_df["paper_return"] > 0).sum()) if "paper_return" in state_df.columns else 0
    best_return = state_df["paper_return"].max() if "paper_return" in state_df.columns else np.nan
    worst_return = state_df["paper_return"].min() if "paper_return" in state_df.columns else np.nan

    lines.extend(
        [
            "",
            (
                f"Candidates: {len(state_df)} | Open positions: {active_candidates} | "
                f"Total position changes: {total_trades} | Positive candidates: {profitable_candidates}/{len(state_df)}"
            ),
            f"Best paper return: {_fmt_pct(best_return)} | Worst paper return: {_fmt_pct(worst_return)}",
            "",
            "Candidate states",
            _format_state_view(state_df),
        ]
    )

    if journal_df.empty:
        lines.extend(["", "Recent journal rows", "No journal rows yet."])
        return "\n".join(lines)

    lines.extend(
        [
            "",
            f"Recent journal rows (last {min(max(1, recent_limit), len(journal_df))})",
            _format_recent_journal(journal_df, recent_limit=recent_limit),
        ]
    )
    return "\n".join(lines)


def _format_state_view(state_df: pd.DataFrame) -> str:
    ordered_cols = [
        "candidate",
        "coin",
        "interval",
        "position",
        "trade_count",
        "paper_return",
        "benchmark_return",
        "alpha_vs_benchmark",
        "processed_candles",
        "active_ratio",
        "max_drawdown",
        "last_prediction",
        "last_signal",
        "last_tradeable",
        "status",
    ]
    available_cols = [col for col in ordered_cols if col in state_df.columns]
    view = state_df[available_cols].copy()

    percent_cols = ["paper_return", "benchmark_return", "alpha_vs_benchmark", "active_ratio", "max_drawdown"]
    for col in percent_cols:
        if col in view.columns:
            view[col] = view[col].map(_fmt_pct)
    if "position" in view.columns:
        view["position"] = view["position"].map(lambda value: _fmt_num(value, digits=1))
    if "last_prediction" in view.columns:
        view["last_prediction"] = view["last_prediction"].map(lambda value: _fmt_num(value, digits=5))
    if "last_signal" in view.columns:
        view["last_signal"] = view["last_signal"].map(lambda value: _fmt_num(value, digits=1))
    return view.to_string(index=False)


def _format_recent_journal(journal_df: pd.DataFrame, *, recent_limit: int) -> str:
    ordered_cols = [
        "processed_at",
        "candidate",
        "event",
        "candle_close",
        "prev_position",
        "new_position",
        "actual_return",
        "net_log_return",
        "trade_cost",
        "status",
        "note",
    ]
    available_cols = [col for col in ordered_cols if col in journal_df.columns]
    view = journal_df.tail(max(1, recent_limit))[available_cols].copy()
    for col in ["prev_position", "new_position"]:
        if col in view.columns:
            view[col] = view[col].map(lambda value: _fmt_num(value, digits=1))
    for col in ["actual_return", "net_log_return", "trade_cost"]:
        if col in view.columns:
            view[col] = view[col].map(_fmt_pct)
    return view.to_string(index=False)


def _fmt_num(value: Any, *, digits: int = 4) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: Any) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value) * 100:.2f}%"


def _file_mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _write_dashboard(session_dir: Path, cfg: PaperConfig, states: dict[str, CandidateRuntimeState]) -> None:
    state_df = _state_table(states)
    state_df.to_csv(session_dir / "candidate_states.csv", index=False)
    recent_df = _load_recent_journal(session_dir, limit=25)

    lines = [
        f"# Paper Dashboard: {cfg.session_name}",
        "",
        f"Updated: {_utc_now_iso()}",
        f"Network: {cfg.network}",
        f"Candidates: {len(cfg.candidates)}",
        "",
        "## Candidate States",
        "",
    ]
    if state_df.empty:
        lines.append("No state yet.")
    else:
        lines.extend(_markdown_table(state_df.head(len(state_df))))

    lines.extend(["", "## Recent Journal Rows", ""])
    if recent_df.empty:
        lines.append("No journal rows yet.")
    else:
        lines.extend(_markdown_table(recent_df.tail(15)))

    (session_dir / "dashboard.md").write_text("\n".join(lines), encoding="utf-8")
    (session_dir / "dashboard.html").write_text(_dashboard_html(cfg, state_df, recent_df), encoding="utf-8")


def _dashboard_html(cfg: PaperConfig, state_df: pd.DataFrame, recent_df: pd.DataFrame) -> str:
    def _frame_to_html(df: pd.DataFrame) -> str:
        if df.empty:
            return "<p>No data yet.</p>"
        return df.to_html(index=False, border=0, justify="left")

    return f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
  <title>Paper Dashboard</title>
  <style>
    body {{ font-family: Georgia, serif; background: linear-gradient(180deg, #f5f0e6, #fffdf8); color: #1f1f1f; margin: 0; padding: 24px; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .card {{ background: rgba(255,255,255,0.88); border: 1px solid #d6ccb9; border-radius: 16px; padding: 18px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(40,25,10,0.08); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e5dccd; padding: 8px 10px; text-align: left; }}
    th {{ background: #f0e6d5; }}
    .meta {{ color: #655b4d; font-size: 14px; }}
  </style>
</head>
<body>
  <div class=\"card\">
    <h1>{cfg.session_name}</h1>
    <div class=\"meta\">Updated: {_utc_now_iso()} | Network: {cfg.network} | Candidates: {len(cfg.candidates)}</div>
  </div>
  <div class=\"card\">
    <h2>Candidate States</h2>
    {_frame_to_html(state_df)}
  </div>
  <div class=\"card\">
    <h2>Recent Journal Rows</h2>
    {_frame_to_html(recent_df.tail(15))}
  </div>
</body>
</html>"""


def _markdown_table(df: pd.DataFrame) -> list[str]:
    frame = df.copy()
    for col in frame.columns:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col] = frame[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return lines


def _load_recent_journal(session_dir: Path, limit: int = 25) -> pd.DataFrame:
    journal_path = session_dir / "decision_journal.csv"
    if not journal_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(journal_path)
    return df.tail(limit).reset_index(drop=True)


def _append_journal_rows(session_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    path = session_dir / "decision_journal.csv"
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


def _write_manifest(session_dir: Path, cfg: PaperConfig) -> None:
    manifest = {
        "network": cfg.network,
        "lookback_candles": cfg.lookback_candles,
        "out_dir": cfg.out_dir,
        "session_name": cfg.session_name,
        "poll_seconds": cfg.poll_seconds,
        "backfill_candles": cfg.backfill_candles,
        "candidates": [
            {
                "name": candidate.name,
                "strategy": asdict(candidate.strategy),
                "fees": asdict(candidate.fees),
                "walk_forward": asdict(candidate.walk_forward),
                "lookback_candles": candidate.lookback_candles,
            }
            for candidate in cfg.candidates
        ],
    }
    (session_dir / "paper_config_snapshot.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def _load_states(session_dir: Path, cfg: PaperConfig) -> dict[str, CandidateRuntimeState]:
    path = session_dir / "state.json"
    existing: dict[str, CandidateRuntimeState] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, payload in data.items():
            existing[name] = CandidateRuntimeState(**payload)

    states: dict[str, CandidateRuntimeState] = {}
    for candidate in cfg.candidates:
        states[candidate.name] = existing.get(
            candidate.name,
            CandidateRuntimeState(
                name=candidate.name,
                coin=candidate.strategy.coin,
                interval=candidate.strategy.interval,
            ),
        )
    return states


def _save_states(session_dir: Path, states: dict[str, CandidateRuntimeState]) -> None:
    payload = {name: asdict(state) for name, state in states.items()}
    (session_dir / "state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


