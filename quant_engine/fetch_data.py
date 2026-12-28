"""Fetch historical 1-minute OHLCV klines from Binance Public REST API."""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import pandas as pd
import requests

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
MAX_LIMIT = 1000
DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch_klines(
    symbol: str,
    interval: str = "1m",
    days: int = 30,
    end_time_ms: int | None = None,
) -> pd.DataFrame:
    """Download historical klines for a symbol over the specified number of days."""
    if end_time_ms is None:
        end_dt = datetime.now(timezone.utc)
        end_time_ms = int(end_dt.timestamp() * 1000)
    else:
        end_dt = datetime.fromtimestamp(end_time_ms / 1000, tz=timezone.utc)

    start_dt = end_dt - timedelta(days=days)
    start_time_ms = int(start_dt.timestamp() * 1000)

    all_rows: List[list] = []
    current_start = start_time_ms

    while current_start < end_time_ms:
        params = {
            "symbol": symbol.upper(),
            "interval": interval,
            "startTime": current_start,
            "endTime": end_time_ms,
            "limit": MAX_LIMIT,
        }
        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()

        if not batch:
            break

        all_rows.extend(batch)
        last_open_time = int(batch[-1][0])
        if last_open_time <= current_start:
            break
        current_start = last_open_time + 60_000  # next 1m candle

        if len(batch) < MAX_LIMIT:
            break
        time.sleep(0.1)  # polite rate-limit

    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=columns)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def save_symbol_data(symbol: str, days: int = 30, output_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Fetch klines for a symbol and save as a gzipped CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    df = fetch_klines(symbol=symbol, interval="1m", days=days)
    out_path = output_dir / f"{symbol.upper()}_1m.csv.gz"
    df.to_csv(out_path, index=False, compression="gzip")
    print(f"[{symbol.upper()}] Saved {len(df)} rows to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Binance 1m historical klines.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        help="Trading pairs to fetch (e.g. BTCUSDT ETHUSDT)",
    )
    parser.add_argument("--days", type=int, default=30, help="Number of days of 1m history")
    args = parser.parse_args()

    for sym in args.symbols:
        save_symbol_data(sym, days=args.days)


if __name__ == "__main__":
    main()
