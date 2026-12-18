"""Synthetic data for the experiments: exact CIR (Heston variance) simulation under Q or P.

The variance equation dv = kappa (theta - v) dt + gamma sqrt(v) dW is sampled with the exact noncentral
chi-square transition (Section 8.1 dynamics); A_t = int_0^t v ds is accumulated with the trapezoid rule.
"""

from typing import Iterator

import numpy as np


def cir_step(v: np.ndarray, kappa: float, theta: float, gamma: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    """One exact CIR transition v_t -> v_{t+dt} (noncentral chi-square)."""
    e = np.exp(-kappa * dt)
    c = gamma**2 * (1.0 - e) / (4.0 * kappa)
    df = 4.0 * kappa * theta / gamma**2
    nc = v * e / c
    return c * rng.noncentral_chisquare(df, nc)


def simulate_cir(
    v0: float | np.ndarray,
    kappa: float,
    theta: float,
    gamma: float,
    dt: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate CIR paths. Returns (V, A) of shape (n_steps + 1, n_paths); A_0 = 0, A trapezoidal."""
    v = np.empty((n_steps + 1, n_paths))
    a = np.zeros((n_steps + 1, n_paths))
    v[0] = v0
    for k in range(n_steps):
        v[k + 1] = cir_step(v[k], kappa, theta, gamma, dt, rng)
        a[k + 1] = a[k] + 0.5 * (v[k] + v[k + 1]) * dt
    return v, a


def simulate_chunks(
    v0: float,
    kappa: float,
    theta: float,
    gamma: float,
    dt: float,
    n_steps: int,
    n_paths: int,
    chunk: int,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (V, A) chunks of at most `chunk` paths so that large Monte Carlo runs stay within memory."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        yield simulate_cir(v0, kappa, theta, gamma, dt, n_steps, m, rng)
        done += m


def stationary_sample(kappa: float, theta: float, gamma: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw from the stationary Gamma(shape 2 kappa theta/gamma^2, rate 2 kappa/gamma^2) law of the CIR process."""
    shape = 2.0 * kappa * theta / gamma**2
    return rng.gamma(shape, gamma**2 / (2.0 * kappa), size=n)
