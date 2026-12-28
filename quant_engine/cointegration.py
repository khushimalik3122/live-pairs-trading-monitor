"""Engle-Granger Cointegration, ADF Test, and Ornstein-Uhlenbeck Half-Life."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint

DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@dataclass
class CointegrationResult:
    pair: str
    n_obs: int
    hedge_ratio_ols: float
    intercept_ols: float
    eg_t_stat: float
    eg_p_value: float
    adf_t_stat: float
    adf_p_value: float
    is_cointegrated: bool
    ou_lambda: float
    half_life_mins: float
    recommended_lookback: int


def load_aligned_log_prices(
    symbol_y: str,
    symbol_x: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> pd.DataFrame:
    """Load two gzipped CSV files and align them on UTC timestamp with log-prices."""
    path_y = raw_dir / f"{symbol_y.upper()}_1m.csv.gz"
    path_x = raw_dir / f"{symbol_x.upper()}_1m.csv.gz"

    df_y = pd.read_csv(path_y, usecols=["timestamp", "close"]).rename(
        columns={"close": "close_y"}
    )
    df_x = pd.read_csv(path_x, usecols=["timestamp", "close"]).rename(
        columns={"close": "close_x"}
    )

    merged = pd.merge(df_y, df_x, on="timestamp", how="inner").dropna()
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    merged["log_y"] = np.log(merged["close_y"])
    merged["log_x"] = np.log(merged["close_x"])
    return merged


def compute_ou_half_life(spread: np.ndarray) -> tuple[float, float]:
    """Estimate OU mean-reversion speed (lambda) and half-life in bars (minutes)."""
    spread_lag = spread[:-1]
    delta_spread = np.diff(spread)

    # OLS: delta_S = lambda * S_{t-1} + c + eps
    design = np.column_stack([spread_lag, np.ones_like(spread_lag)])
    lam, _ = np.linalg.lstsq(design, delta_spread, rcond=None)[0]

    if lam >= 0:
        return float(lam), float("inf")

    half_life = -np.log(2.0) / lam
    return float(lam), float(half_life)


def analyze_pair(
    symbol_y: str,
    symbol_x: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    significance: float = 0.05,
) -> CointegrationResult:
    """Run Engle-Granger cointegration, ADF test, and OU half-life on a pair."""
    df = load_aligned_log_prices(symbol_y, symbol_x, raw_dir=raw_dir)
    y = df["log_y"].to_numpy()
    x = df["log_x"].to_numpy()

    # Static OLS for initial spread & Engle-Granger
    design = np.column_stack([x, np.ones_like(x)])
    beta, alpha = np.linalg.lstsq(design, y, rcond=None)[0]
    spread = y - beta * x - alpha

    eg_t_stat, eg_p_value, _ = coint(y, x)
    adf_t_stat, adf_p_value, *_ = adfuller(spread, maxlag=1, autolag=None)

    ou_lambda, half_life = compute_ou_half_life(spread)
    lookback = int(np.clip(round(half_life * 1.5), 20, 1440)) if np.isfinite(half_life) else 120

    return CointegrationResult(
        pair=f"{symbol_y.upper()}/{symbol_x.upper()}",
        n_obs=len(df),
        hedge_ratio_ols=float(beta),
        intercept_ols=float(alpha),
        eg_t_stat=float(eg_t_stat),
        eg_p_value=float(eg_p_value),
        adf_t_stat=float(adf_t_stat),
        adf_p_value=float(adf_p_value),
        is_cointegrated=bool(eg_p_value < significance),
        ou_lambda=ou_lambda,
        half_life_mins=half_life,
        recommended_lookback=lookback,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cointegration & OU half-life analysis.")
    parser.add_argument("--y", default="BTCUSDT", help="Dependent asset (e.g. BTCUSDT)")
    parser.add_argument("--x", default="ETHUSDT", help="Independent asset (e.g. ETHUSDT)")
    args = parser.parse_args()

    res = analyze_pair(args.y, args.x)
    print(f"\n=== Cointegration Report: {res.pair} ({res.n_obs} 1m bars) ===")
    print(f"OLS Hedge Ratio (beta):  {res.hedge_ratio_ols:.6f}")
    print(f"OLS Intercept (alpha):   {res.intercept_ols:.6f}")
    print(f"Engle-Granger t-stat:    {res.eg_t_stat:.4f} (p = {res.eg_p_value:.6f})")
    print(f"ADF Residual t-stat:     {res.adf_t_stat:.4f} (p = {res.adf_p_value:.6f})")
    print(f"Cointegrated (p < 0.05): {res.is_cointegrated}")
    print(f"OU Half-Life (mins):     {res.half_life_mins:.2f}")
    print(f"Recommended Lookback:    {res.recommended_lookback} bars\n")


if __name__ == "__main__":
    main()
