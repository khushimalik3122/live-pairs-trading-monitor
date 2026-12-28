import { KalmanFilter2D, RingBuffer } from "./kalman.js";
import { PaperTrader } from "./paper_trader.js";
import { BinanceWSClient, BookTick } from "./ws_client.js";

declare const Plotly: {
  newPlot: (el: string, data: unknown[], layout: unknown, config?: unknown) => void;
  extendTraces: (el: string, update: unknown, indices: number[], maxPoints?: number) => void;
};

const MAX_PLOT_POINTS = 180;
const UI_THROTTLE_MS = 200;
let lastRenderTime = 0;
let wsClient: BinanceWSClient | null = null;
let kalman = new KalmanFilter2D(1e-5, 1e-5, 1e-2);
let ringBuffer = new RingBuffer(120);
const trader = new PaperTrader();
let isRunning = false;

function getEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

async function loadBacktestMetrics(): Promise<void> {
  try {
    const resp = await fetch("../data/backtest_metrics.json");
    if (!resp.ok) return;
    const data = await resp.json();
    getEl("kpi-sharpe").textContent = `${data.oos_sharpe}`;
    getEl("kpi-mdd").textContent = `${data.oos_max_drawdown_pct}%`;
  } catch {
    // Fallback if opened without root data/
  }
}

function initCharts(): void {
  const baseLayout = {
    paper_bgcolor: "#0F172A",
    plot_bgcolor: "#0F172A",
    font: { color: "#94A3B8", family: "Inter, system-ui, sans-serif", size: 11 },
    margin: { t: 28, r: 20, b: 36, l: 48 },
    xaxis: { gridcolor: "#1E293B", showgrid: true },
    yaxis: { gridcolor: "#1E293B", showgrid: true },
  };

  Plotly.newPlot(
    "chart-zscore",
    [{ x: [], y: [], mode: "lines", name: "Z-Score", line: { color: "#38BDF8", width: 2 } }],
    {
      ...baseLayout,
      title: { text: "Live Spread Z-Score (±2σ Signal, ±4σ Circuit Breaker)", font: { color: "#E2E8F0", size: 13 } },
      yaxis: { ...baseLayout.yaxis, range: [-4.5, 4.5] },
      shapes: [
        { type: "line", y0: 2, y1: 2, x0: 0, x1: 1, xref: "paper", line: { color: "#EF4444", dash: "dash", width: 1 } },
        { type: "line", y0: -2, y1: -2, x0: 0, x1: 1, xref: "paper", line: { color: "#10B981", dash: "dash", width: 1 } },
        { type: "line", y0: 4, y1: 4, x0: 0, x1: 1, xref: "paper", line: { color: "#F59E0B", dash: "dot", width: 1 } },
        { type: "line", y0: -4, y1: -4, x0: 0, x1: 1, xref: "paper", line: { color: "#F59E0B", dash: "dot", width: 1 } },
      ],
    },
    { responsive: true, displayModeBar: false }
  );

  Plotly.newPlot(
    "chart-beta",
    [
      { x: [], y: [], mode: "lines", name: "Kalman β_t", line: { color: "#10B981", width: 2 } },
      { x: [], y: [], mode: "lines", name: "Paper P&L ($)", yaxis: "y2", line: { color: "#A78BFA", width: 2 } },
    ],
    {
      ...baseLayout,
      title: { text: "Dynamic Kalman Hedge Ratio (β_t) & Cumulative Paper P&L", font: { color: "#E2E8F0", size: 13 } },
      yaxis: { ...baseLayout.yaxis, title: "β_t" },
      yaxis2: { title: "P&L ($)", overlaying: "y", side: "right", showgrid: false },
    },
    { responsive: true, displayModeBar: false }
  );
}

function updateUI(z: number, beta: number, latencyMs: number): void {
  const state = trader.getState();
  const pnlUsd = trader.getNetPnlUsd();
  const pnlPct = trader.getNetPnlPct();

  const pnlEl = getEl("kpi-pnl");
  pnlEl.textContent = `${pnlUsd >= 0 ? "+" : ""}$${pnlUsd.toFixed(2)} (${pnlPct.toFixed(2)}%)`;
  pnlEl.className = `kpi-value ${pnlUsd >= 0 ? "text-emerald" : "text-crimson"}`;

  getEl("kpi-latency").textContent = `${latencyMs.toFixed(2)} ms`;
  getEl("kpi-beta").textContent = beta.toFixed(4);
  getEl("kpi-z").textContent = z.toFixed(2);

  const cbEl = getEl("kpi-circuit");
  cbEl.textContent = state.circuitStatus;
  cbEl.className = `badge ${state.circuitStatus === "ACTIVE" ? "badge-emerald" : "badge-crimson"}`;

  const tbody = getEl("ledger-body");
  tbody.innerHTML = state.trades
    .slice(0, 50)
    .map(
      (t) => `
      <tr>
        <td>${t.timestamp.slice(11, 19)}</td>
        <td>${t.pair}</td>
        <td class="${t.side === "LONG" ? "text-emerald" : "text-crimson"}">${t.side}</td>
        <td>${t.qtyY} / ${t.qtyX}</td>
        <td>${t.entryZ} → ${t.exitZ}</td>
        <td>$${t.feesAndSlippageUsd.toFixed(2)}</td>
        <td class="${t.realizedPnlUsd >= 0 ? "text-emerald" : "text-crimson"}">${t.realizedPnlUsd >= 0 ? "+" : ""}$${t.realizedPnlUsd.toFixed(2)}</td>
      </tr>`
    )
    .join("");
}

function handleTick(yTick: BookTick, xTick: BookTick): void {
  const t0 = performance.now();
  const logY = Math.log(yTick.mid);
  const logX = Math.log(xTick.mid);

  const res = kalman.step(logX, logY);
  ringBuffer.push(res.spread);
  const z = ringBuffer.zScore(res.spread);

  const pair = `${yTick.symbol}/${xTick.symbol}`;
  const avgHalfSpread = (yTick.halfSpreadPct + xTick.halfSpreadPct) / 2.0;
  trader.evaluate(pair, z, res.spread, res.beta, yTick.mid, xTick.mid, avgHalfSpread);

  const latencyMs = performance.now() - t0;
  const nowMs = performance.now();
  if (nowMs - lastRenderTime < UI_THROTTLE_MS) return;
  lastRenderTime = nowMs;

  const now = new Date();
  Plotly.extendTraces("chart-zscore", { x: [[now]], y: [[z]] }, [0], MAX_PLOT_POINTS);
  Plotly.extendTraces(
    "chart-beta",
    { x: [[now], [now]], y: [[res.beta], [trader.getNetPnlUsd()]] },
    [0, 1],
    MAX_PLOT_POINTS
  );

  updateUI(z, res.beta, latencyMs);
}

function toggleFeed(): void {
  const btn = getEl<HTMLButtonElement>("btn-toggle");
  const pairSelect = getEl<HTMLSelectElement>("pair-select");

  if (isRunning) {
    wsClient?.disconnect();
    isRunning = false;
    btn.textContent = "Start Live Feed";
    btn.className = "btn btn-emerald";
    return;
  }

  const [symY, symX] = pairSelect.value.split("/");
  kalman = new KalmanFilter2D(1e-5, 1e-5, 1e-2);
  ringBuffer.clear();

  wsClient = new BinanceWSClient(symY, symX, handleTick, (connected) => {
    getEl("ws-status").textContent = connected ? "WS: CONNECTED" : "WS: DISCONNECTED";
  });
  wsClient.connect();
  isRunning = true;
  btn.textContent = "Pause Live Feed";
  btn.className = "btn btn-crimson";
}

document.addEventListener("DOMContentLoaded", () => {
  initCharts();
  loadBacktestMetrics();
  updateUI(0, 1, 0);

  getEl("btn-toggle").addEventListener("click", toggleFeed);
  getEl("btn-reset").addEventListener("click", () => {
    trader.reset();
    updateUI(0, 1, 0);
  });
  getEl("btn-export").addEventListener("click", () => {
    const csv = trader.exportCsv();
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "paper_trades.csv";
    a.click();
    URL.revokeObjectURL(url);
  });
});
