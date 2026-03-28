from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

MAINNET_INFO_URL = "https://api.hyperliquid.xyz"
TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz"
MAINNET_WS_URL = "wss://api.hyperliquid.xyz/ws"
TESTNET_WS_URL = "wss://api.hyperliquid-testnet.xyz/ws"

TIME_INTERVALS = (
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1M",
)

INTERVAL_TO_MS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "2h": 2 * 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "8h": 8 * 60 * 60_000,
    "12h": 12 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
    "3d": 3 * 24 * 60 * 60_000,
    "1w": 7 * 24 * 60 * 60_000,
    # Month candles are irregular in practice. This approximation is only used
    # for requesting recent windows and annualization heuristics.
    "1M": 30 * 24 * 60 * 60_000,
}


def interval_to_ms(interval: str) -> int:
    if interval not in INTERVAL_TO_MS:
        raise ValueError(f"Unsupported interval: {interval}")
    return INTERVAL_TO_MS[interval]


def interval_to_hours(interval: str) -> float:
    return interval_to_ms(interval) / 3_600_000.0


def periods_per_year(interval: str) -> float:
    return 365.0 * 24.0 / interval_to_hours(interval)


def _to_millis(ts: datetime | int) -> int:
    if isinstance(ts, int):
        return ts
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return int(ts.timestamp() * 1000)


class HyperliquidInfoClient:
    def __init__(self, network: str = "mainnet", timeout_s: float = 15.0):
        if network not in {"mainnet", "testnet"}:
            raise ValueError("network must be 'mainnet' or 'testnet'")
        self.network = network
        self.base_url = MAINNET_INFO_URL if network == "mainnet" else TESTNET_INFO_URL
        self.timeout_s = timeout_s

    def _post_info(self, payload: dict[str, Any]) -> Any:
        resp = requests.post(
            f"{self.base_url}/info",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(data["error"])
        return data

    def candle_snapshot(
        self,
        coin: str,
        interval: str,
        start_time: datetime | int,
        end_time: datetime | int,
    ) -> list[dict[str, Any]]:
        return self._post_info(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": _to_millis(start_time),
                    "endTime": _to_millis(end_time),
                },
            }
        )

    def fetch_candles_paginated(
        self,
        coin: str,
        interval: str,
        start_time: datetime,
        end_time: datetime,
        max_batch_candles: int = 500,
    ) -> pd.DataFrame:
        if interval not in TIME_INTERVALS:
            raise ValueError(f"Unsupported interval: {interval}")
        if max_batch_candles <= 0:
            raise ValueError("max_batch_candles must be positive")

        interval_ms = interval_to_ms(interval)
        start_ms = _to_millis(start_time)
        end_ms = _to_millis(end_time)
        cursor = start_ms
        window_ms = interval_ms * max_batch_candles
        candles: list[dict[str, Any]] = []

        while cursor < end_ms:
            batch_end = min(cursor + window_ms, end_ms)
            batch = self.candle_snapshot(coin, interval, cursor, batch_end)

            if not batch:
                cursor = batch_end
                continue

            candles.extend(batch)
            last_ts = int(batch[-1]["t"])
            next_cursor = max(batch_end, last_ts + interval_ms)
            if next_cursor <= cursor:
                next_cursor = cursor + interval_ms
            cursor = next_cursor

        return candles_to_df(candles)

    def fetch_recent_candles(
        self,
        coin: str,
        interval: str,
        lookback_candles: int,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        if lookback_candles > 5000:
            raise ValueError(
                "Hyperliquid only exposes the most recent 5000 candles. "
                "Use lookback_candles <= 5000."
            )

        end = end_time or datetime.now(timezone.utc)
        start = end - timedelta(milliseconds=interval_to_ms(interval) * lookback_candles)
        return self.fetch_candles_paginated(coin, interval, start, end)


def candles_to_df(candles: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    if df.empty:
        return df

    df = df.drop_duplicates(subset=["t"]).sort_values("t").reset_index(drop=True)
    for ts_col in ("t", "T"):
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    for price_col in ("o", "h", "l", "c", "v"):
        if price_col in df.columns:
            df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    return df
