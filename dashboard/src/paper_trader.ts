export type PositionSide = "LONG" | "SHORT" | "FLAT";
export type CircuitStatus = "ACTIVE" | "HALTED";

export interface TradeRecord {
  id: string;
  timestamp: string;
  pair: string;
  side: "LONG" | "SHORT";
  qtyY: number;
  qtyX: number;
  entryZ: number;
  exitZ: number;
  feesAndSlippageUsd: number;
  realizedPnlUsd: number;
}

export interface PaperState {
  capitalUsd: number;
  position: PositionSide;
  entrySpread: number;
  entryZ: number;
  entryQtyY: number;
  entryQtyX: number;
  circuitStatus: CircuitStatus;
  trades: TradeRecord[];
}

const STORAGE_KEY = "pairs_monitor_paper_state_v1";
const INITIAL_CAPITAL = 10_000;
const TAKER_FEE_RATE = 0.0006; // 0.06%

export class PaperTrader {
  private state: PaperState;

  constructor() {
    this.state = this.loadState();
  }

  private loadState(): PaperState {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) return JSON.parse(raw) as PaperState;
    } catch {
      // ignore storage errors
    }
    return {
      capitalUsd: INITIAL_CAPITAL,
      position: "FLAT",
      entrySpread: 0,
      entryZ: 0,
      entryQtyY: 0,
      entryQtyX: 0,
      circuitStatus: "ACTIVE",
      trades: [],
    };
  }

  private saveState(): void {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.state));
    } catch {
      // ignore storage errors
    }
  }

  public getState(): PaperState {
    return this.state;
  }

  public getNetPnlUsd(): number {
    return this.state.capitalUsd - INITIAL_CAPITAL;
  }

  public getNetPnlPct(): number {
    return (this.getNetPnlUsd() / INITIAL_CAPITAL) * 100.0;
  }

  public reset(): void {
    this.state = {
      capitalUsd: INITIAL_CAPITAL,
      position: "FLAT",
      entrySpread: 0,
      entryZ: 0,
      entryQtyY: 0,
      entryQtyX: 0,
      circuitStatus: "ACTIVE",
      trades: [],
    };
    this.saveState();
  }

  public evaluate(
    pair: string,
    z: number,
    spread: number,
    beta: number,
    priceY: number,
    priceX: number,
    halfSpreadPct: number
  ): void {
    if (this.state.circuitStatus === "HALTED") return;

    const notional = 1000; // $1,000 per leg

    // Hard Stop-Loss / Circuit Breaker: |Z| > 4.0
    if (Math.abs(z) > 4.0) {
      if (this.state.position !== "FLAT") {
        this.closePosition(pair, z, spread, notional, halfSpreadPct);
      }
      this.state.circuitStatus = "HALTED";
      this.saveState();
      return;
    }

    // Take-Profit Exit: |Z| < 0.2
    if (this.state.position !== "FLAT" && Math.abs(z) < 0.2) {
      this.closePosition(pair, z, spread, notional, halfSpreadPct);
      this.saveState();
      return;
    }

    // Entry Signals
    if (this.state.position === "FLAT") {
      if (z > 2.0) {
        this.openPosition("SHORT", z, spread, beta, priceY, priceX, notional);
      } else if (z < -2.0) {
        this.openPosition("LONG", z, spread, beta, priceY, priceX, notional);
      }
    }
  }

  private openPosition(
    side: "LONG" | "SHORT",
    z: number,
    spread: number,
    beta: number,
    priceY: number,
    priceX: number,
    notional: number
  ): void {
    this.state.position = side;
    this.state.entryZ = z;
    this.state.entrySpread = spread;
    this.state.entryQtyY = notional / priceY;
    this.state.entryQtyX = (notional * Math.abs(beta)) / priceX;
    this.saveState();
  }

  private closePosition(
    pair: string,
    exitZ: number,
    spread: number,
    notional: number,
    halfSpreadPct: number
  ): void {
    const dir = this.state.position === "LONG" ? 1 : -1;
    const rawPnl = dir * (spread - this.state.entrySpread) * notional;
    const costUsd = 2.0 * notional * (TAKER_FEE_RATE + halfSpreadPct);
    const netPnl = rawPnl - costUsd;

    this.state.capitalUsd += netPnl;
    this.state.trades.unshift({
      id: `${Date.now()}`,
      timestamp: new Date().toISOString(),
      pair,
      side: this.state.position as "LONG" | "SHORT",
      qtyY: Number(this.state.entryQtyY.toFixed(4)),
      qtyX: Number(this.state.entryQtyX.toFixed(4)),
      entryZ: Number(this.state.entryZ.toFixed(2)),
      exitZ: Number(exitZ.toFixed(2)),
      feesAndSlippageUsd: Number(costUsd.toFixed(2)),
      realizedPnlUsd: Number(netPnl.toFixed(2)),
    });

    this.state.position = "FLAT";
  }

  public exportCsv(): string {
    const header = "Timestamp,Pair,Side,QtyY,QtyX,EntryZ,ExitZ,FeesSlippageUSD,RealizedPnlUSD";
    const rows = this.state.trades.map(
      (t) =>
        `${t.timestamp},${t.pair},${t.side},${t.qtyY},${t.qtyX},${t.entryZ},${t.exitZ},${t.feesAndSlippageUsd},${t.realizedPnlUsd}`
    );
    return [header, ...rows].join("\n");
  }
}
