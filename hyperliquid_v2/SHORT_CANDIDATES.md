# Short Candidate Notes

As of March 25, 2026, the first credible short-only region from `hyperliquid_v2/output/`
is concentrated in `ETH 4h`, not in BTC and not in the faster `1h` setups.

## What Failed

- Most `BTC 1h`, `ETH 1h`, and `SOL 1h` short-only cases were negative after costs.
- Nearly all `BTC 4h` and `SOL 4h` short-only cases were still negative.
- The short side looks much more regime-sensitive than the long side.

## What Looked Best

From `hyperliquid_v2/output/sweep_20260325T172232Z/leaderboard.csv`:

1. ETH 4h, short-only, lags `1,3,6,12,24`, threshold `0.0003`, `align_24_96`, no volume filter
   - total return: `17.09%`
   - market benchmark over same window: `-34.33%`
   - excess return vs benchmark: `51.42%`
   - max drawdown: `-29.89%`
   - active ratio: `14.57%`

2. ETH 4h, short-only, lags `1,2,3,6,12`, threshold `0.0005`, `align_24_96`, `min_volume_zscore_24=0.0`
   - total return: `27.37%`
   - market benchmark over same window: `-34.33%`
   - excess return vs benchmark: `61.70%`
   - max drawdown: `-9.04%`
   - active ratio: `4.27%`

3. ETH 4h, short-only, lags `1,2,3,6,12`, threshold `0.0008`, `align_24_96`, `min_volume_zscore_24=0.0`
   - total return: `20.04%`
   - market benchmark over same window: `-34.33%`
   - excess return vs benchmark: `54.37%`
   - max drawdown: `-10.50%`
   - active ratio: `3.34%`

4. ETH 4h, short-only, lags `1,2,3,6,12`, threshold `0.0003`, `align_24_96`, `min_volume_zscore_24=0.0`
   - total return: `25.04%`
   - market benchmark over same window: `-34.33%`
   - excess return vs benchmark: `59.37%`
   - max drawdown: `-11.47%`
   - active ratio: `4.96%`

## What This Means

This does not prove a live short edge.
It means the first short-only setups worth paper-trading are ETH `4h` setups with a strong
trend alignment filter and, in most cases, at least average volume.

## Next Step

These candidates are now packaged into `hyperliquid_v2/paper_candidates_short.json`
so we can run them in the background and validate them forward instead of watching
raw sweep outputs.
