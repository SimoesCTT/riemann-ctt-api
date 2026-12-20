"""Riemann-CTT Reservoir (Single mode) — NumPy port of the Rust v0.8.1 model.

Faithful to rust/src/lib.rs in SimoesCTT's Riemann-CTT Reservoir:
- 48 complex resonators, frequencies mapped linearly from the first 48
  Riemann zeta-zero heights gamma_n into [0.005, 0.40] cycles/step,
  constant-Q=5 poles, golden-angle input coupling phases, soft state
  bound z/(1+0.05|z|), quadratic + coherence features (stride 25).
- 6^3 spectral vorticity field: Biot-Savart velocity recovery,
  advection + vortex stretching, divergence-free projection, exact
  diffusion (alpha=0.3, dt=0.35), 2/3 dealiasing, hard norm bound 4.0,
  forcing gain 6.0 from the oscillator bank into low modes.
- Ridge readout, standardised features, fixed lambda=1e-3
  (SINGLE_READOUT_LAMBDA, the Single-mode default; Ensemble is the
  paid/opt-in four-reservoir mode and is not in this demo).

Random weights use the same SplitMix64 + Box-Muller stream as the Rust
code, so weights match the Rust model for the same seed.

Copyright (c) 2026 Americo Simoes (SimoesCTT). Source-available for
evaluation of this demo only; see LICENSE.
"""
import numpy as np

GAMMA_ZEROS_48 = np.array([
    14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259,
    32.9350615877, 37.5861781588, 40.9187190121, 43.3270732809,
    48.0051508812, 49.7738324777, 52.9703214777, 56.4462476971,
    59.3470440026, 60.8317785246, 65.1125440481, 67.0798105295,
    69.5464017112, 72.0671576745, 75.7046906991, 77.1448400689,
    79.3373750202, 82.9103808541, 84.7354929805, 87.4252746131,
    88.8091112076, 92.4918992706, 94.6513440405, 95.8706342282,
    98.8311942182, 101.3178510057, 103.7255380405, 105.4466230523,
    107.1686111843, 111.0295355432, 111.8746591770, 114.3202209155,
    116.2266803209, 118.7907828660, 121.3701250024, 122.9468292936,
    124.2568185543, 127.5166838796, 129.5787042000, 131.0876885309,
    133.4977372030, 134.7565097534, 138.1160420545, 139.7362089521,
])

SINGLE_READOUT_LAMBDA = 1e-3
_MASK = (1 << 64) - 1


class Rng:
    """SplitMix64 + Box-Muller, identical stream to the Rust Rng."""

    def __init__(self, seed: int):
        self.state = (seed ^ 0x9E3779B97F4A7C15) & _MASK
        self.spare = None

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)

    def normal(self) -> float:
        if self.spare is not None:
            v, self.spare = self.spare, None
            return v
        u1 = max(self.uniform(), 1e-300)
        u2 = self.uniform()
        r = np.sqrt(-2.0 * np.log(u1))
        t = 2.0 * np.pi * u2
        self.spare = r * np.sin(t)
        return r * np.cos(t)


class SpectralField:
    """6^3 pseudo-spectral vorticity field, as in the Rust model."""

    def __init__(self, n: int = 6, alpha: float = 0.3):
        self.n, self.alpha, self.dt = n, alpha, 0.35
        k1 = np.array([i if (i <= n // 2 and not (n % 2 == 0 and i == n // 2))
                       else i - n for i in range(n)], dtype=float)
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        self.k = np.stack([kx, ky, kz])            # (3,n,n,n)
        self.k2 = kx**2 + ky**2 + kz**2
        kmax = n // 3
        self.dealias = (np.abs(kx) <= kmax) & (np.abs(ky) <= kmax) & (np.abs(kz) <= kmax)
        self.diffusion = np.exp(-alpha * self.k2 * self.dt)
        self.feat_mask = (self.k2 > 0) & (self.k2 <= 5.0)
        self.omega_hat = np.zeros((3, n, n, n), dtype=complex)

    def reset(self):
        self.omega_hat[:] = 0

    def _project(self, v):
        kdotv = np.sum(self.k * v, axis=0)
        safe = np.where(self.k2 == 0, 1.0, self.k2)
        v = v - self.k * (kdotv / safe)[None]
        v[:, self.k2 == 0] = 0
        return v

    def step(self, forcing_hat):
        k, k2, w = self.k, self.k2, self.omega_hat
        cross = np.stack([
            k[1] * w[2] - k[2] * w[1],
            k[2] * w[0] - k[0] * w[2],
            k[0] * w[1] - k[1] * w[0],
        ])
        safe = np.where(k2 == 0, 1.0, k2)
        u_hat = 1j * cross / safe[None]
        u_hat[:, k2 == 0] = 0
        u = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
        w_real = np.fft.ifftn(w, axes=(1, 2, 3)).real
        # spectral derivatives: d/dx_j via i*k_j in Fourier space
        du = np.empty((3, 3) + w.shape[1:])
        dw = np.empty((3, 3) + w.shape[1:])
        for i in range(3):
            for j in range(3):
                du[i, j] = np.fft.ifftn(1j * k[j] * u_hat[i]).real
                dw[i, j] = np.fft.ifftn(1j * k[j] * w[i]).real
        nonlin = np.empty_like(w_real)
        for i in range(3):
            nonlin[i] = sum(w_real[j] * du[i, j] - u[j] * dw[i, j] for j in range(3))
        rhs = np.fft.fftn(nonlin, axes=(1, 2, 3)) + forcing_hat
        w_hat = (w + rhs * self.dt) * self.diffusion[None]
        w_hat = self._project(w_hat)
        w_hat[:, ~self.dealias] = 0
        norm = np.sqrt(np.mean(np.abs(w_hat) ** 2))
        if norm > 4.0:
            w_hat *= 4.0 / norm
        self.omega_hat = w_hat

    def features(self):
        scale = 1.0 / self.n**3
        vals = self.omega_hat[:, self.feat_mask] * scale   # (3, modes)
        return np.concatenate([vals.real.ravel(), vals.imag.ravel()])


class Reservoir:
    """Single Riemann-CTT reservoir, univariate input, default config."""

    N_OSC, GRID, ALPHA = 48, 6, 0.3
    INPUT_GAIN, FORCING_GAIN, FIELD_WEIGHT = 1.0, 6.0, 1.0
    Q_FACTOR, F_LO, F_HI, COH_STRIDE = 5.0, 0.005, 0.40, 25

    def __init__(self, seed: int = 0):
        rng = Rng(seed)
        g = GAMMA_ZEROS_48
        self.freqs = self.F_LO + (self.F_HI - self.F_LO) * (g - g[0]) / (g[-1] - g[0])
        radius = np.minimum(np.exp(-np.pi * self.freqs / self.Q_FACTOR), 0.999)
        self.poles = np.exp(2j * np.pi * self.freqs) * radius
        phases = np.exp(1j * np.arange(self.N_OSC) * 2.399963)
        self.w_in = phases * np.array([rng.normal() for _ in range(self.N_OSC)])
        self.field = SpectralField(self.GRID, self.ALPHA)
        self.modes = np.argwhere((self.field.k2 > 0) & (self.field.k2 <= 2.0))
        nrows = 3 * len(self.modes)
        self.forcing_map = np.array(
            [[complex(rng.normal(), rng.normal()) for _ in range(self.N_OSC)]
             for _ in range(nrows)]) / np.sqrt(self.N_OSC)
        self.z = np.zeros(self.N_OSC, dtype=complex)

    def reset(self):
        self.z[:] = 0
        self.field.reset()

    def step(self, u: float) -> np.ndarray:
        z = self.poles * self.z + self.w_in * (self.INPUT_GAIN * u)
        self.z = z / (1.0 + 0.05 * np.abs(z))
        quad = np.abs(self.z) ** 2
        coh = (self.z[:-1] * np.conj(self.z[(np.arange(self.N_OSC - 1)
                                             + self.COH_STRIDE) % self.N_OSC])).real
        forcing = np.zeros((3, self.GRID, self.GRID, self.GRID), dtype=complex)
        s = self.forcing_map @ self.z * self.FORCING_GAIN
        # forcing_map rows are (mode, component) in order:
        # row r belongs to mode r//3, component r%3.
        for r in range(len(s)):
            mode = self.modes[r // 3]
            forcing[r % 3][tuple(mode)] = s[r]
        self.field.step(forcing)
        return np.concatenate([[u], self.z.real, self.z.imag, quad, coh,
                               self.field.features() * self.FIELD_WEIGHT])

    def run(self, series: np.ndarray, washout: int) -> np.ndarray:
        self.reset()
        feats = [self.step(float(u)) for u in series]
        return np.array(feats[washout:])


class RidgeReadout:
    """Standardised ridge, fixed lambda (Single mode)."""

    def __init__(self, lam: float = SINGLE_READOUT_LAMBDA):
        self.lam = lam

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale = np.where(scale == 0, 1.0, scale)
        self.y_mean = y.mean()
        xc = (x - self.mean) / self.scale
        a = xc.T @ xc + self.lam * len(x) * np.eye(x.shape[1])
        self.w = np.linalg.solve(a, xc.T @ (y - self.y_mean))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.y_mean + ((x - self.mean) / self.scale) @ self.w


def forecast_and_anomaly(series, horizon: int, seed: int = 0):
    """Fit one-step-ahead Single reservoir on `series` (standardised
    internally), return (forecast, anomaly_scores, info).

    anomaly_scores[i] is the robust z-score (median/MAD) of the
    one-step residual at input index i+washout+1.
    """
    x = np.asarray(series, dtype=float)
    mu, sd = float(x.mean()), float(x.std()) or 1.0
    xs = (x - mu) / sd
    washout = max(10, min(50, len(xs) // 5))
    reservoir = Reservoir(seed=seed)
    feats = reservoir.run(xs[:-1], washout)       # state after x[t]
    targets = xs[washout + 1:]                    # predict x[t+1]
    readout = RidgeReadout().fit(feats, targets)
    fitted = readout.predict(feats)
    residuals = targets - fitted
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med)) or 1e-12
    scores = np.abs(residuals - med) / (1.4826 * mad)
    # recursive multi-step forecast from the end state
    preds, last = [], float(xs[-1])
    # state currently sits after xs[-2]; advance with xs[-1] first
    feat = reservoir.step(last)
    for _ in range(horizon):
        # clip recursive feedback to +-4 sigma of the training series:
        # a stability guard so a bad step cannot run away
        nxt = float(np.clip(readout.predict(feat[None])[0], -4.0, 4.0))
        preds.append(nxt)
        feat = reservoir.step(nxt)
    forecast = np.array(preds) * sd + mu
    info = {
        "washout": washout,
        "feature_dim": int(feats.shape[1]),
        "one_step_rmse": float(np.sqrt(np.mean(residuals**2)) * sd),
        "anomaly_threshold": 6.0,
        "anomaly_start_index": washout + 1,
    }
    return forecast, scores, info
