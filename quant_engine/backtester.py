"""Walk-Forward Out-of-Sample (OOS) Backtester with Realistic Friction & Circuit Breaker."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from quant_engine.cointegration import load_aligned_log_prices
from quant_engine.kalman_filter import KalmanFilter2D

DEFAULT_METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "backtest_metrics.json"


@dataclass
class BacktestMetrics:
    pair: str
    in_sample_bars: int
    oos_bars: int
    q_opt: float
    r_opt: float
    lookback: int
    taker_fee_bps: float
    slippage_bps: float
    oos_sharpe: float
    oos_sortino: float
    oos_max_drawdown_pct: float
    oos_total_return_pct: float
    oos_win_rate_pct: float
    oos_profit_factor: float
    oos_num_trades: int
    circuit_breaker_halts: int


def simulate_strategy(
    log_y: np.ndarray,
    log_x: np.ndarray,
    q: float,
    r: float,
    lookback: int = 120,
    entry_z: float = 2.0,
    exit_z: float = 0.2,
    stop_z: float = 4.0,
    fee_rate: float = 0.0006,       # 0.06% taker fee per leg
    slippage_rate: float = 0.0002,  # 0.02% half bid-ask spread
) -> dict:
    """Simulate dollar-neutral pairs trading on Kalman innovation spread."""
    kf = KalmanFilter2D(q_beta=q, q_alpha=q, r_obs=r)
    betas, _, spreads = kf.filter_series(log_x, log_y)

    n = len(spreads)
    z_scores = np.zeros(n, dtype=np.float64)
    for i in range(lookback, n):
        window = spreads[i - lookback : i]
        std = np.std(window)
        if std > 1e-12:
            z_scores[i] = (spreads[i] - np.mean(window)) / std

    position = 0  # +1 = LONG spread, -1 = SHORT spread, 0 = FLAT
    entry_spread = 0.0
    trade_returns: list[float] = []
    bar_returns = np.zeros(n, dtype=np.float64)
    halts = 0
    round_trip_cost = 2.0 * (fee_rate + slippage_rate)  # 2 legs

    for i in range(lookback, n):
        z = z_scores[i]
        prev_pos = position

        # Circuit breaker: |Z| > 4.0 -> immediate halt & close
        if position != 0 and abs(z) > stop_z:
            raw_ret = position * (spreads[i] - entry_spread)
            net_ret = raw_ret - round_trip_cost
            trade_returns.append(net_ret)
            bar_returns[i] = net_ret
            position = 0
            halts += 1
            continue

        # Take-profit exit
        if position != 0 and abs(z) < exit_z:
            raw_ret = position * (spreads[i] - entry_spread)
            net_ret = raw_ret - round_trip_cost
            trade_returns.append(net_ret)
            bar_returns[i] = net_ret
            position = 0
        # Entry signals (only if flat and within circuit breaker)
        elif position == 0 and abs(z) <= stop_z:
            if z > entry_z:
                position = -1  # SHORT spread
                entry_spread = spreads[i]
            elif z < -entry_z:
                position = 1   # LONG spread
                entry_spread = spreads[i]

        # Mark-to-market unrealized bar return when holding
        if prev_pos != 0 and position == prev_pos:
            bar_returns[i] = prev_pos * (spreads[i] - spreads[i - 1])

    # Performance metrics (annualized for 1m crypto: 525,600 mins/year)
    ann_factor = np.sqrt(525_600)
    mean_ret = np.mean(bar_returns)
    std_ret = np.std(bar_returns)
    sharpe = float((mean_ret / std_ret) * ann_factor) if std_ret > 1e-12 else 0.0

    downside = bar_returns[bar_returns < 0]
    down_std = np.std(downside) if len(downside) > 0 else 0.0
    sortino = float((mean_ret / down_std) * ann_factor) if down_std > 1e-12 else 0.0

    equity = np.cumprod(1.0 + bar_returns)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_dd_pct = float(np.min(drawdown) * 100.0)
    total_ret_pct = float((equity[-1] - 1.0) * 100.0)

    wins = [t for t in trade_returns if t > 0]
    losses = [t for t in trade_returns if t <= 0]
    win_rate = float(len(wins) / len(trade_returns) * 100.0) if trade_returns else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_profit > 0 else 0.0)

    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd_pct": max_dd_pct,
        "total_ret_pct": total_ret_pct,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "num_trades": len(trade_returns),
        "halts": halts,
    }


def run_walk_forward(symbol_y: str = "BTCUSDT", symbol_x: str = "ETHUSDT") -> BacktestMetrics:
    """Tune (Q, R) on first 70% IS data, evaluate strictly on unseen 30% OOS data."""
    df = load_aligned_log_prices(symbol_y, symbol_x)
    y = df["log_y"].to_numpy()
    x = df["log_x"].to_numpy()

    split_idx = int(len(df) * 0.70)
    y_is, x_is = y[:split_idx], x[:split_idx]
    y_oos, x_oos = y[split_idx:], x[split_idx:]

    # Grid search (Q, R) on In-Sample 70%
    q_grid = [1e-6, 1e-5, 1e-4]
    r_grid = [1e-4, 1e-3, 1e-2]
    best_sharpe = -np.inf
    best_q, best_r = 1e-5, 1e-3

    for q in q_grid:
        for r in r_grid:
            res = simulate_strategy(y_is, x_is, q=q, r=r)
            if res["num_trades"] >= 5 and res["sharpe"] > best_sharpe:
                best_sharpe = res["sharpe"]
                best_q, best_r = q, r

    # Strict Out-of-Sample 30% evaluation
    oos = simulate_strategy(y_oos, x_oos, q=best_q, r=best_r)

    return BacktestMetrics(
        pair=f"{symbol_y.upper()}/{symbol_x.upper()}",
        in_sample_bars=split_idx,
        oos_bars=len(y_oos),
        q_opt=best_q,
        r_opt=best_r,
        lookback=120,
        taker_fee_bps=6.0,
        slippage_bps=2.0,
        oos_sharpe=round(oos["sharpe"], 3),
        oos_sortino=round(oos["sortino"], 3),
        oos_max_drawdown_pct=round(oos["max_dd_pct"], 2),
        oos_total_return_pct=round(oos["total_ret_pct"], 2),
        oos_win_rate_pct=round(oos["win_rate_pct"], 2),
        oos_profit_factor=round(oos["profit_factor"], 2),
        oos_num_trades=oos["num_trades"],
        circuit_breaker_halts=oos["halts"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Walk-Forward OOS Backtest.")
    parser.add_argument("--y", default="BTCUSDT")
    parser.add_argument("--x", default="ETHUSDT")
    args = parser.parse_args()

    metrics = run_walk_forward(args.y, args.x)
    DEFAULT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, indent=2)

    print(f"\n=== Walk-Forward OOS Backtest: {metrics.pair} ===")
    print(f"Tuned (Q, R):       ({metrics.q_opt}, {metrics.r_opt})")
    print(f"OOS Sharpe Ratio:   {metrics.oos_sharpe}")
    print(f"OOS Sortino Ratio:  {metrics.oos_sortino}")
    print(f"OOS Max Drawdown:   {metrics.oos_max_drawdown_pct}%")
    print(f"OOS Total Return:   {metrics.oos_total_return_pct}%")
    print(f"OOS Win Rate:       {metrics.oos_win_rate_pct}% ({metrics.oos_num_trades} trades)")
    print(f"Circuit Breakers:   {metrics.circuit_breaker_halts}")
    print(f"Exported to:        {DEFAULT_METRICS_PATH}\n")


if __name__ == "__main__":
    main()
