"""Numerical parity & stability tests between Python and TypeScript/JS Kalman Filter."""

import json
import subprocess
from pathlib import Path

import numpy as np

from quant_engine.kalman_filter import KalmanFilter2D

ROOT_DIR = Path(__file__).resolve().parent.parent
JS_KALMAN_PATH = ROOT_DIR / "dashboard" / "dist" / "kalman.js"


def test_kalman_stability() -> None:
    """Verify KalmanFilter2D converges on a synthetic cointegrated series."""
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, 0.01, 300)) + 7.5
    true_beta, true_alpha = 1.35, 0.85
    y = true_beta * x + true_alpha + rng.normal(0, 0.002, 300)

    kf = KalmanFilter2D(q_beta=1e-5, q_alpha=1e-5, r_obs=1e-3)
    betas, alphas, spreads = kf.filter_series(x, y)

    assert np.isfinite(betas).all()
    assert np.isfinite(alphas).all()
    assert np.isfinite(spreads).all()
    assert abs(betas[-1] - true_beta) < 0.25


def test_python_vs_js_numerical_parity() -> None:
    """Verify Python KalmanFilter2D and compiled JS KalmanFilter2D match to 1e-10."""
    assert JS_KALMAN_PATH.exists(), "Run 'npm run build' in dashboard/ first."

    rng = np.random.default_rng(7)
    x = np.linspace(7.0, 8.0, 50) + rng.normal(0, 0.01, 50)
    y = 1.3 * x + 0.9 + rng.normal(0, 0.005, 50)

    kf_py = KalmanFilter2D(q_beta=1e-5, q_alpha=1e-5, r_obs=1e-2)
    betas_py, alphas_py, spreads_py = kf_py.filter_series(x, y)

    node_script = f"""
    import {{ KalmanFilter2D }} from '{JS_KALMAN_PATH.as_uri()}';
    const x = {json.dumps(x.tolist())};
    const y = {json.dumps(y.tolist())};
    const kf = new KalmanFilter2D(1e-5, 1e-5, 1e-2);
    const betas = [], alphas = [], spreads = [];
    for (let i = 0; i < x.length; i++) {{
      const res = kf.step(x[i], y[i]);
      betas.push(res.beta);
      alphas.push(res.alpha);
      spreads.push(res.spread);
    }}
    console.log(JSON.stringify({{ betas, alphas, spreads }}));
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        capture_output=True,
        text=True,
        check=True,
    )
    js_out = json.loads(proc.stdout)

    np.testing.assert_allclose(betas_py, js_out["betas"], atol=1e-10)
    np.testing.assert_allclose(alphas_py, js_out["alphas"], atol=1e-10)
    np.testing.assert_allclose(spreads_py, js_out["spreads"], atol=1e-10)
