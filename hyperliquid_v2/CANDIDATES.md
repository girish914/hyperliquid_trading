# Candidate Notes

As of March 25, 2026, the research in `hyperliquid_v2/output/` suggests the first
credible region is:

- long-only
- 4h candles
- trend filter enabled
- volume filter at or above average volume often helps

## What Failed

- Most `15m` setups were strongly negative after taker costs and churn.
- Most `1h` setups were still negative after costs.
- Simple no-filter versions underperformed badly.

## What Looked Best

From `hyperliquid_v2/output/sweep_20260325T073449Z/leaderboard.csv`:

1. ETH 4h, lags `1,3,6,12,24`, threshold `0.0005`, `align_24`, `min_volume_zscore_24=0.0`
   - total return: `10.91%`
   - market benchmark over same window: `-37.21%`
   - max drawdown: `-7.56%`
   - active ratio: `8.40%`

2. BTC 4h, lags `1,2,3,6,12`, threshold `0.0005`, `align_24`, `min_volume_zscore_24=0.0`
   - total return: `4.93%`
   - market benchmark over same window: `-37.47%`
   - max drawdown: `-5.35%`
   - active ratio: `5.06%`

3. BTC 4h, lags `1,2,3,6,12`, threshold `0.0003`, `align_24_96`, `min_volume_zscore_24=0.0`
   - total return: `2.02%`
   - market benchmark over same window: `-37.47%`
   - max drawdown: `-3.55%`
   - active ratio: `3.13%`

## How To Read This

This does not mean these setups are safe to trade live.
It means these are the first ones that survived our current backtest assumptions.
They are good candidates for paper trading and deeper validation.

## Next Research Step

Before live trading, do these in order:

1. Re-run the top candidates with longer history when we have a better data plan.
2. Add funding history instead of assuming zero.
3. Build a paper-trading runner on testnet or dry-run mode.
4. Add hard risk limits and monitoring.
