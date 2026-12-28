"""2x2 State-Space Kalman Filter for Dynamic Hedge Ratio [beta_t, alpha_t]."""

from dataclasses import dataclass
import numpy as np


@dataclass
class KalmanStepResult:
    beta: float
    alpha: float
    spread: float  # one-step prediction error (innovation) e_t
    innovation_var: float


class KalmanFilter2D:
    """Recursive 2x2 Kalman Filter for y_t = beta_t * x_t + alpha_t + v_t."""

    def __init__(
        self,
        q_beta: float = 1e-5,
        q_alpha: float = 1e-5,
        r_obs: float = 1e-3,
        init_beta: float = 1.0,
        init_alpha: float = 0.0,
        init_cov: float = 1.0,
    ) -> None:
        self.Q = np.diag([q_beta, q_alpha]).astype(np.float64)
        self.R = float(r_obs)
        self.theta = np.array([init_beta, init_alpha], dtype=np.float64)
        self.P = np.eye(2, dtype=np.float64) * init_cov

    def step(self, x_t: float, y_t: float) -> KalmanStepResult:
        """Perform one predict-update cycle and return updated state + innovation."""
        # Predict
        theta_pred = self.theta
        P_pred = self.P + self.Q

        # Observation matrix H = [x_t, 1.0]
        H = np.array([x_t, 1.0], dtype=np.float64)
        y_pred = float(H @ theta_pred)
        e_t = float(y_t - y_pred)

        # Innovation variance S = H P_pred H^T + R
        PH = P_pred @ H
        S = float(H @ PH + self.R)

        # Kalman gain K = P_pred H^T / S
        K = PH / S

        # Update state and covariance
        self.theta = theta_pred + K * e_t
        self.P = P_pred - np.outer(K, PH)

        return KalmanStepResult(
            beta=float(self.theta[0]),
            alpha=float(self.theta[1]),
            spread=e_t,
            innovation_var=S,
        )

    def filter_series(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run Kalman filter over arrays x, y and return (betas, alphas, spreads)."""
        n = len(x)
        betas = np.empty(n, dtype=np.float64)
        alphas = np.empty(n, dtype=np.float64)
        spreads = np.empty(n, dtype=np.float64)

        for i in range(n):
            res = self.step(float(x[i]), float(y[i]))
            betas[i] = res.beta
            alphas[i] = res.alpha
            spreads[i] = res.spread

        return betas, alphas, spreads
