from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import ResearchConfig, StrategyConfig, SweepConfig, resolve_model_kind, resolve_trade_side
from .data import HyperliquidInfoClient
from .runner import create_case_slug, run_research_case, write_case_artifacts


def run_sweep(cfg: SweepConfig) -> tuple[Path, pd.DataFrame]:
    client = HyperliquidInfoClient(network=cfg.network)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_dir / f"sweep_{run_stamp}"
    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    candle_cache: dict[tuple[str, str], pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    cases = list(iter_sweep_cases(cfg))

    for ix, research_cfg in enumerate(cases, start=1):
        case_key = (research_cfg.strategy.coin, research_cfg.strategy.interval)
        if case_key not in candle_cache:
            candle_cache[case_key] = client.fetch_recent_candles(
                coin=research_cfg.strategy.coin,
                interval=research_cfg.strategy.interval,
                lookback_candles=research_cfg.lookback_candles,
            )

        result = run_research_case(
            research_cfg,
            client=client,
            raw_df=candle_cache[case_key],
        )
        case_slug = create_case_slug(research_cfg)
        case_dir = cases_dir / f"{ix:03d}_{case_slug}"
        artifact_dir = write_case_artifacts(
            case_dir,
            research_cfg,
            result,
            extra_metadata={"case_index": ix},
        )

        row = build_leaderboard_row(
            ix=ix,
            research_cfg=research_cfg,
            metrics=result["metrics"],
            case_dir=artifact_dir,
        )
        rows.append(row)
        print(
            f"[{ix}/{len(cases)}] {research_cfg.strategy.coin} {research_cfg.strategy.interval} "
            f"model={row['model_kind']} side={row['trade_side']} lags={research_cfg.strategy.feature_lags} "
            f"thr={research_cfg.strategy.min_signal_abs} trend={research_cfg.strategy.trend_filter_mode} "
            f"score={row['risk_adjusted_score']:.4f}"
        )

    leaderboard = pd.DataFrame(rows)
    leaderboard = leaderboard.sort_values(
        by=["risk_adjusted_score", "sharpe_like", "excess_return_vs_market", "max_drawdown"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    leaderboard.insert(0, "rank", range(1, len(leaderboard) + 1))

    (run_dir / "leaderboard.csv").write_text(
        leaderboard.to_csv(index=False),
        encoding="utf-8",
    )
    (run_dir / "leaderboard.json").write_text(
        json.dumps(leaderboard.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    (run_dir / "leaderboard.md").write_text(
        leaderboard_to_markdown(leaderboard, top_n=cfg.top_n_markdown),
        encoding="utf-8",
    )
    (run_dir / "sweep_config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2),
        encoding="utf-8",
    )
    return run_dir, leaderboard


def iter_sweep_cases(cfg: SweepConfig) -> Iterable[ResearchConfig]:
    trade_sides = cfg.trade_side_values or ["both" if value else "long_only" for value in cfg.long_short_values]

    for coin in cfg.coins:
        for interval in cfg.intervals:
            for lag_set in cfg.feature_lag_sets:
                for threshold in cfg.min_signal_abs_values:
                    for trade_side in trade_sides:
                        for flat_when_neutral in cfg.flat_when_neutral_values:
                            for trend_filter_mode in cfg.trend_filter_modes:
                                for min_volume_zscore_24 in cfg.min_volume_zscore_24_values:
                                    for min_realized_vol_24 in cfg.min_realized_vol_24_values:
                                        for max_realized_vol_24 in cfg.max_realized_vol_24_values:
                                            strategy = StrategyConfig(
                                                coin=coin,
                                                interval=interval,
                                                feature_lags=list(lag_set),
                                                min_signal_abs=threshold,
                                                long_short=(trade_side == "both"),
                                                trade_side=trade_side,
                                                flat_when_neutral=flat_when_neutral,
                                                trend_filter_mode=trend_filter_mode,
                                                min_volume_zscore_24=min_volume_zscore_24,
                                                min_realized_vol_24=min_realized_vol_24,
                                                max_realized_vol_24=max_realized_vol_24,
                                            )
                                            yield ResearchConfig(
                                                network=cfg.network,
                                                lookback_candles=cfg.lookback_candles,
                                                out_dir=cfg.out_dir,
                                                strategy=strategy,
                                                fees=replace(cfg.fees),
                                                walk_forward=replace(cfg.walk_forward),
                                                model=replace(cfg.model),
                                            )


def build_leaderboard_row(
    *,
    ix: int,
    research_cfg: ResearchConfig,
    metrics: dict[str, Any],
    case_dir: Path,
) -> dict[str, Any]:
    row = {
        "case_index": ix,
        "coin": research_cfg.strategy.coin,
        "interval": research_cfg.strategy.interval,
        "model_kind": resolve_model_kind(research_cfg.model),
        "feature_lags": ",".join(str(x) for x in research_cfg.strategy.feature_lags),
        "min_signal_abs": research_cfg.strategy.min_signal_abs,
        "trade_side": resolve_trade_side(research_cfg.strategy),
        "long_short": research_cfg.strategy.long_short,
        "flat_when_neutral": research_cfg.strategy.flat_when_neutral,
        "trend_filter_mode": research_cfg.strategy.trend_filter_mode,
        "min_volume_zscore_24": research_cfg.strategy.min_volume_zscore_24,
        "min_realized_vol_24": research_cfg.strategy.min_realized_vol_24,
        "max_realized_vol_24": research_cfg.strategy.max_realized_vol_24,
        "case_dir": str(case_dir),
    }
    row.update(metrics)
    row["risk_adjusted_score"] = compute_risk_adjusted_score(metrics)
    return row


def compute_risk_adjusted_score(metrics: dict[str, Any]) -> float:
    drawdown_penalty = max(0.0, 1.0 + float(metrics["max_drawdown"]))
    activity_penalty = min(1.0, max(0.25, float(metrics["active_ratio"]) / 0.2))
    benchmark_penalty = min(1.0, max(0.2, 1.0 + float(metrics["excess_return_vs_market"])))
    return float(metrics["sharpe_like"]) * drawdown_penalty * activity_penalty * benchmark_penalty


def leaderboard_to_markdown(leaderboard: pd.DataFrame, top_n: int = 15) -> str:
    top = leaderboard.head(top_n).copy()
    columns = [
        "rank",
        "coin",
        "interval",
        "model_kind",
        "trade_side",
        "feature_lags",
        "min_signal_abs",
        "trend_filter_mode",
        "risk_adjusted_score",
        "sharpe_like",
        "total_return",
        "market_total_return",
        "excess_return_vs_market",
        "max_drawdown",
        "active_ratio",
        "case_dir",
    ]

    def fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [header, divider]
    for _, row in top.loc[:, columns].iterrows():
        rows.append("| " + " | ".join(fmt(row[col]) for col in columns) + " |")
    return "\n".join(rows)
