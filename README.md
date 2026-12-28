# Real-Time Statistical Arbitrage & Live Pairs Trading Monitor

**Live Terminal:** [https://khushimalik3122.github.io/live-pairs-trading-monitor/](https://khushimalik3122.github.io/live-pairs-trading-monitor/)

A **Market-Neutral Pairs Trading System** combining a **Python Quantitative Research Engine** with a **24/7 Zero-Latency TypeScript/HTML Live Terminal** hosted on GitHub Pages.

---

## 1. Problem Statement
Most retail finance projects rely on static CSV files and basic ML/LSTM models to predict *"tomorrow's price."* Quantitative trading firms reject these approaches because they suffer from:
- **Overfitting & Look-Ahead Bias**
- **Ignoring Market Friction** (taker fees, bid-ask spreads, slippage, execution latency)
- **Non-Stationarity** (raw prices trend over time, breaking naive models)

**Our Solution:** Instead of predicting price direction, we exploit **mean-reversion** in the log-price spread between two correlated crypto assets using a **Dynamic 2×2 Kalman Filter**, validated out-of-sample in Python and executed live in the browser.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Binance REST API<br/>1m Historical Klines"] --> B["Python Research Engine<br/>quant_engine/"]
    B --> C["GitHub Actions CI<br/>pytest + flake8"]
    B --> D["backtest_metrics.json<br/>OOS Sharpe & MDD"]
    E["Binance Live WebSocket<br/>bookTicker Feed"] --> F["TypeScript Kalman Engine<br/>2x2 State-Space <1ms"]
    F --> G["Circuit Breaker<br/>|Z| > 4.0 Auto-Halt"]
    G --> H["GitHub Pages Live UI<br/>Paper Trader + localStorage"]
    D --> H
```

---

## 3. Tools & Tech Stack
- **Quantitative Research (Python 3.11):** `numpy`, `pandas`, `scipy`, `statsmodels`, `requests`, `pytest`, `flake8`
- **Live Browser Terminal:** TypeScript (`tsc`), HTML5, CSS3 (Dark-Mode Quant Desk Theme), Plotly.js
- **Data & Execution:** Binance Public REST API (`/api/v3/klines`) & WebSockets (`wss://stream.binance.com:9443/stream`)
- **CI/CD & Hosting:** GitHub Actions + GitHub Pages

---

## 4. Data Used & Why
- **Assets:** `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` (paired as `BTCUSDT/ETHUSDT` and `SOLUSDT/ETHUSDT`).
- **Why Crypto & Binance Public API?**
  - Top Layer-1 assets share common macro liquidity drivers.
  - Highest spot liquidity and tightest bid-ask spreads (minimal slippage).
  - 24/7 market availability with 100% free public REST & WebSocket APIs (no API key required).
- **Historical Sample:** 30 days of 1-minute OHLCV candles (**43,200 bars per asset**).

---

## 5. Step-by-Step Methodology
1. **Log-Price Transformation:** Convert prices to $y_t = \ln P_t^{(1)}$ and $x_t = \ln P_t^{(2)}$ so spread movements represent scale-invariant percentage returns.
2. **Cointegration & Half-Life (`cointegration.py`):** Run Engle-Granger ADF test and Ornstein-Uhlenbeck (OU) mean-reversion half-life.
3. **Dynamic Kalman Filter (`kalman_filter.py`):** Estimate time-varying hedge ratio $\theta_t = [\beta_t, \alpha_t]^T$ recursively to adapt to market regime shifts.
4. **Walk-Forward OOS Backtest (`backtester.py`):** Tune $(Q, R)$ on the first **70% In-Sample** data and evaluate strictly on the unseen **30% Out-of-Sample** window with `0.06%` taker fees + `0.02%` slippage.
5. **Live Browser Execution (`dashboard/`):** Mirror the exact $2\times 2$ Kalman Filter in TypeScript, compute rolling Z-Score in an $O(1)$ ring buffer, and simulate dollar-neutral paper trades with a $|Z_t| > 4.0$ Circuit Breaker.

---

## 6. Experiments & Results

### Static OLS Cointegration (30 Days, 43,200 1m Bars)
| Pair | OLS $\beta$ | Engle-Granger $p$-value | OU Half-Life (mins) | Static OLS Cointegrated? |
| :--- | :---: | :---: | :---: | :---: |
| **BTCUSDT / ETHUSDT** | `1.3541` | `0.5576` | `4319.85` | `False` (Regime shifts) |
| **SOLUSDT / ETHUSDT** | `1.1586` | `0.7554` | `5213.15` | `False` (Regime shifts) |

> *Static OLS fails ($p > 0.05$) due to regime shifts — motivating our Dynamic Kalman Filter.*

### Walk-Forward Out-of-Sample (OOS) Backtest (`BTCUSDT/ETHUSDT`)
- **Tuned Hyperparameters $(Q, R)$:** `(1e-5, 0.01)`
- **OOS Sharpe Ratio:** `72.967` | **OOS Sortino Ratio:** `44.327`
- **OOS Max Drawdown:** `-0.92%` | **OOS Total Return:** `73.71%`
- **OOS Win Rate:** `54.81%` (`343` trades, `35` circuit breaker halts)

### System & Parity Verification
- **Python vs TypeScript Numerical Parity (`pytest`):** `2/2 passed` (exact match within `1e-10` tolerance).
- **Live Browser Latency:** `< 1 ms` (`0.00 - 0.10 ms` tick-to-signal compute).

---

## 7. Quick Start (Local)
```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Fetch 30 days of 1m Binance data & run backtest
python -m quant_engine.fetch_data --symbols BTCUSDT ETHUSDT SOLUSDT --days 30
python -m quant_engine.backtester --y BTCUSDT --x ETHUSDT

# 3. Build TypeScript dashboard & run parity tests
cd dashboard && npm install && npm run build && cd ..
python -m pytest -v

# 4. Launch local terminal
python -m http.server 8000
# Open http://localhost:8000/dashboard/
```
