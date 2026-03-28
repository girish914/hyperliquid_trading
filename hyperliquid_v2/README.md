# Hyperliquid V2 Research Workspace

This folder is a clean workspace for rebuilding the original bot into something
we can trust on testnet before we even think about real capital.

## What This Version Does

- Downloads recent Hyperliquid candles with pagination-aware requests.
- Builds a richer feature frame than the original single-lag setup.
- Runs walk-forward linear-regression evaluation instead of a single split.
- Applies simple but realistic taker costs and slippage assumptions.
- Supports trend and liquidity regime filters.
- Runs multi-market parameter sweeps and builds a leaderboard.
- Includes a multi-candidate paper trader for forward validation.
- Saves every research run to timestamped output folders.

## What This Version Does Not Do Yet

- It does not place live orders.
- It does not guarantee profits.
- It does not yet model real hourly funding history from Hyperliquid.
- It does not yet use order-book depth for slippage estimation.

That is intentional. We first need an honest research loop.

## Why This Exists

The original repo is useful as a learning prototype, but it mixes live trading
with weak validation. This workspace separates research from execution so we can
answer the right question first:

"Does the signal survive out-of-sample once fees and churn are included?"

## Workflow

1. Pull recent candles from Hyperliquid.
2. Build lag, range, volatility, trend, and volume features.
3. Run walk-forward training and prediction windows.
4. Simulate a taker strategy with fees, slippage, and regime filters.
5. Compare against a simple long benchmark before changing anything.
6. Paper trade the best candidates in parallel before any real capital is used.

## Quick Start

Use the built-in defaults:

```bash
python -m hyperliquid_v2
```

Or use a JSON config:

```bash
python -m hyperliquid_v2 --config hyperliquid_v2/example_config.json
```

Run a sweep and build a leaderboard:

```bash
python -m hyperliquid_v2 --sweep-config hyperliquid_v2/example_sweep_config.json
```

Run the paper trader once:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates.json
```

Run the event-driven replay engine:

```bash
python -m hyperliquid_v2 --event-config hyperliquid_v2/event_replay_example.json
```

Outputs are saved under `hyperliquid_v2/output/`, `hyperliquid_v2/paper_output/`, and `hyperliquid_v2/event_output/`.

## Current Research Defaults

- Coin: `BTC`
- Interval: `1h`
- Lookback: `4500` candles
- Model: walk-forward linear regression
- Fee assumption: `4.5` taker bps plus `1.0` slippage bps

The taker fee default is based on the Hyperliquid perps fee page current as of
March 25, 2026.

## Regime Filters

The current strategy config supports:

- `trend_filter_mode = "none"`
- `trend_filter_mode = "align_24"`
- `trend_filter_mode = "align_24_96"`
- `min_volume_zscore_24`
- `min_realized_vol_24`
- `max_realized_vol_24`

These are not magic. They are just guardrails that try to stop the model from
trading against the broader move or in weak conditions.

## Paper Validation

The paper trader:

- tracks multiple shortlisted candidates in parallel
- backfills recent candles on startup so the dashboard is immediately useful
- writes state snapshots, journals, and dashboards
- lets us compare live paper behavior to the research expectations

See `hyperliquid_v2/PAPER_TRADING.md` for details.

## Event-Driven Replay Engine

There is now a second research path for a more live-like workflow.

The event engine:

- replays historical data one event at a time instead of scoring one full dataframe in a batch
- keeps the strategy loop in the same shape we would want for live trading
- retrains on rolling labeled history after each new candle close
- supports technical indicators plus optional trade and order-book microstructure inputs
- can run on candle-only data now and absorb local trade or book files later

The current implementation is replay-first. If you provide local trade or book
files, it will roll them into per-interval features like spread, imbalance, and
trade-flow imbalance before each candle-close decision.

## Important Hyperliquid Notes

- Hyperliquid docs say candle snapshot data is limited to the most recent `5000`
  candles, so large historical backtests need a different data plan.
- Hyperliquid docs say websocket connections can be closed if no message is sent
  for `60` seconds, so production trading needs heartbeat handling.
- Hyperliquid funding is paid hourly, so a real perp backtest should eventually
  include funding history instead of assuming zero.
- Hyperliquid uses tick size and lot size constraints, so future live execution
  must respect asset metadata.

## Sweep Leaderboard

Sweep runs save one folder per case and a top-level leaderboard with:

- `leaderboard.csv`
- `leaderboard.json`
- `leaderboard.md`

The ranking focuses on risk-adjusted return, drawdown, activity, and whether the
strategy beats a simple long benchmark over the same out-of-sample period.

This is still not a production-grade portfolio objective. It is just a practical
way to stop obviously bad setups from floating to the top while we research.

## Sources

- About Hyperliquid: https://hyperliquid.gitbook.io/hyperliquid-docs
- API overview: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api
- Info endpoint: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint
- Websocket: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket
- Timeouts and heartbeats: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/timeouts-and-heartbeats
- Fees: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees
- Funding: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding
- Order types: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/order-types
- Official Python SDK: https://github.com/hyperliquid-dex/hyperliquid-python-sdk

