export interface BookTick {
  symbol: string;
  bid: number;
  ask: number;
  mid: number;
  halfSpreadPct: number;
  timestamp: number;
}

export type SyncTickCallback = (yTick: BookTick, xTick: BookTick) => void;

export class BinanceWSClient {
  private ws: WebSocket | null = null;
  private symbolY: string;
  private symbolX: string;
  private latestY: BookTick | null = null;
  private latestX: BookTick | null = null;
  private onTick: SyncTickCallback;
  private onStatus: (connected: boolean) => void;
  private shouldReconnect = false;

  constructor(
    symbolY: string,
    symbolX: string,
    onTick: SyncTickCallback,
    onStatus: (connected: boolean) => void
  ) {
    this.symbolY = symbolY.toLowerCase();
    this.symbolX = symbolX.toLowerCase();
    this.onTick = onTick;
    this.onStatus = onStatus;
  }

  public connect(): void {
    this.shouldReconnect = true;
    const streams = `${this.symbolY}@bookTicker/${this.symbolX}@bookTicker`;
    const url = `wss://stream.binance.com:9443/stream?streams=${streams}`;

    this.ws = new WebSocket(url);

    this.ws.onopen = () => {
      this.onStatus(true);
    };

    this.ws.onmessage = (event: MessageEvent) => {
      try {
        const msg = JSON.parse(event.data);
        const data = msg.data ?? msg;
        if (!data || !data.s || !data.b || !data.a) return;

        const sym = (data.s as string).toLowerCase();
        const bid = parseFloat(data.b);
        const ask = parseFloat(data.a);
        const mid = (bid + ask) / 2.0;
        const halfSpreadPct = mid > 0 ? (ask - bid) / (2.0 * mid) : 0.0;

        const tick: BookTick = {
          symbol: sym.toUpperCase(),
          bid,
          ask,
          mid,
          halfSpreadPct,
          timestamp: performance.now(),
        };

        if (sym === this.symbolY) {
          this.latestY = tick;
        } else if (sym === this.symbolX) {
          this.latestX = tick;
        }

        if (this.latestY && this.latestX) {
          this.onTick(this.latestY, this.latestX);
        }
      } catch {
        // Ignore malformed frames
      }
    };

    this.ws.onclose = () => {
      this.onStatus(false);
      if (this.shouldReconnect) {
        setTimeout(() => this.connect(), 2000);
      }
    };

    this.ws.onerror = () => {
      this.ws?.close();
    };
  }

  public disconnect(): void {
    this.shouldReconnect = false;
    this.ws?.close();
    this.ws = null;
    this.onStatus(false);
  }
}
