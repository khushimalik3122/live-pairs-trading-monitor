export interface KalmanStepResult {
  beta: number;
  alpha: number;
  spread: number;
  innovationVar: number;
}

/**
 * 2x2 State-Space Kalman Filter mirroring quant_engine/kalman_filter.py.
 * State vector: theta_t = [beta_t, alpha_t]^T
 * Observation:  y_t = beta_t * x_t + alpha_t + v_t
 */
export class KalmanFilter2D {
  private qBeta: number;
  private qAlpha: number;
  private rObs: number;
  private beta: number;
  private alpha: number;
  // 2x2 covariance matrix P stored as [p00, p01, p10, p11]
  private p00: number;
  private p01: number;
  private p10: number;
  private p11: number;

  constructor(
    qBeta = 1e-5,
    qAlpha = 1e-5,
    rObs = 1e-2,
    initBeta = 1.0,
    initAlpha = 0.0,
    initCov = 1.0
  ) {
    this.qBeta = qBeta;
    this.qAlpha = qAlpha;
    this.rObs = rObs;
    this.beta = initBeta;
    this.alpha = initAlpha;
    this.p00 = initCov;
    this.p01 = 0.0;
    this.p10 = 0.0;
    this.p11 = initCov;
  }

  public step(xT: number, yT: number): KalmanStepResult {
    // Predict: P_pred = P + Q
    const pp00 = this.p00 + this.qBeta;
    const pp01 = this.p01;
    const pp10 = this.p10;
    const pp11 = this.p11 + this.qAlpha;

    // Observation H = [xT, 1.0]
    const yPred = this.beta * xT + this.alpha;
    const eT = yT - yPred;

    // PH = P_pred @ H
    const ph0 = pp00 * xT + pp01;
    const ph1 = pp10 * xT + pp11;

    // Innovation variance S = H @ PH + R
    const S = xT * ph0 + ph1 + this.rObs;

    // Kalman gain K = PH / S
    const k0 = ph0 / S;
    const k1 = ph1 / S;

    // Update state
    this.beta += k0 * eT;
    this.alpha += k1 * eT;

    // Update covariance: P = P_pred - outer(K, PH)
    this.p00 = pp00 - k0 * ph0;
    this.p01 = pp01 - k0 * ph1;
    this.p10 = pp10 - k1 * ph0;
    this.p11 = pp11 - k1 * ph1;

    return {
      beta: this.beta,
      alpha: this.alpha,
      spread: eT,
      innovationVar: S,
    };
  }
}

/**
 * Fixed-capacity O(1) Ring Buffer for rolling Z-Score calculation.
 */
export class RingBuffer {
  private buffer: Float64Array;
  private capacity: number;
  private head = 0;
  private count = 0;

  constructor(capacity = 120) {
    this.capacity = capacity;
    this.buffer = new Float64Array(capacity);
  }

  public push(value: number): void {
    this.buffer[this.head] = value;
    this.head = (this.head + 1) % this.capacity;
    if (this.count < this.capacity) {
      this.count++;
    }
  }

  public zScore(current: number): number {
    if (this.count < 20) return 0.0;
    let sum = 0.0;
    for (let i = 0; i < this.count; i++) {
      sum += this.buffer[i];
    }
    const mean = sum / this.count;
    let sqDiff = 0.0;
    for (let i = 0; i < this.count; i++) {
      const d = this.buffer[i] - mean;
      sqDiff += d * d;
    }
    const std = Math.sqrt(sqDiff / this.count);
    return std > 1e-12 ? (current - mean) / std : 0.0;
  }

  public clear(): void {
    this.head = 0;
    this.count = 0;
  }
}
