# Riemann-CTT Reservoir — free demo API

A free, no-signup demo of the **Riemann-CTT Reservoir** (v0.8.1,
Single mode) behind a small HTTP API. POST a time series, get a
forecast and per-point anomaly scores back. A demo page with a chart
is served at `/`.

## What the model is

A bank of 48 complex resonators whose frequencies follow the
distribution of Riemann zeta-zero heights forces a dissipative
spectral vorticity field (Biot–Savart velocity recovery, advection +
vortex stretching, divergence-free projection, exact diffusion, 2/3
dealiasing, hard state bound). Only a linear ridge readout trains —
convex, fast, no backpropagation. This demo runs **Single mode**: one
reservoir, fixed readout lambda = 1e-3, exactly the default
configuration of the v0.8.1 release. The four-reservoir Ensemble
accuracy mode (~4x compute) is an explicit opt-in in the licensed
release and is not in this demo.

Honest scope: measured results are task-dependent. In the release
benchmarks the gamma-distribution bank beat log-spaced/log-random
banks and a comparable echo-state network on NARMA-10 and
Mackey–Glass and matched them on real speaker-independent spoken
digits; on some tasks a plain ESN wins. "Zeros in order are special"
is **not** claimed — a shuffled gamma bank also performs well. This
is a forecasting/signal-processing tool, not a general AI, and it
says nothing about the Riemann hypothesis. Test it on your own data;
that is what the demo is for.

## Endpoints

| Route | What |
|---|---|
| `GET /` | Demo page: run the sample or paste your own series, chart included |
| `GET /health` | `{"status": "ok", ...}` |
| `GET /stats` | Public aggregate traffic counters (see below) |
| `POST /forecast` | `{"series": [...], "horizon": 24}` → forecast + anomaly scores |
| `POST /demo` | Built-in sample series (two sines + one injected spike) |

Free demo limits: **60–500 points**, horizon **1–50**, 30
requests/hour/IP. Anomaly scores are robust z-scores (median/MAD) of
one-step-ahead residuals; indices scoring above 6 are flagged.

```bash
curl -X POST https://<your-render-service>.onrender.com/demo

curl -X POST https://<your-render-service>.onrender.com/forecast \
  -H 'Content-Type: application/json' \
  -d '{"series": [0.1, 0.4, 0.9, "... at least 60 numbers ..."], "horizon": 24}'
```

Response (abridged):

```json
{
  "model": "Riemann-CTT Reservoir v0.8.1, Single mode (1 reservoir, fixed lambda=1e-3)",
  "points": 300,
  "horizon": 24,
  "forecast": [/* 24 numbers */],
  "anomaly_scores": [/* robust z per point from anomaly_start_index */],
  "anomaly_indices": [220],
  "one_step_rmse": 0.0123,
  "upgrade": { "note": "...", "research_licence": "https://payhip.com/b/6zHrs" }
}
```

## Traffic logging

Every request is counted in memory (total, per endpoint, per UTC day,
forecast calls, errors, unique visitors, last request time) and logged
as one structured JSON line on stdout, which Render captures in its
log stream. `GET /stats` returns the aggregate counters as JSON.

Visitor IPs are never stored or logged raw: each IP is HMAC-SHA256
hashed with a random per-process secret and only the digest is kept,
solely to count unique visitors. `/stats` shows no IPs, hashed or
otherwise.

Honest limitation: the counters live in process memory and **reset
whenever the service restarts or wakes from sleep**. The Render free
tier has no persistent disk, so `/stats` reports traffic since the
current process started (it includes `started_at` and uptime), not
all-time traffic.

## Run it yourself

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000
# open http://localhost:8000
```

Deploy on Render: this repo carries a `render.yaml` blueprint (free
web service, health check `/health`). In the Render dashboard:
**New → Blueprint → connect this repository → Apply**. Note the free
tier sleeps when idle, so the first request after a quiet spell can
take about a minute.

## Pricing / licensing

- **This demo** is free to try, within the limits above.
- **Paid API keys via Stripe** (longer series, Ensemble mode, higher
  limits) are coming.
- **Research licence** (individual, non-commercial, full source +
  benchmarks): US$49.99 at https://payhip.com/b/6zHrs
- **Commercial use** — product, service, SaaS, internal business use,
  redistribution, AI training/deployment — needs a written licence,
  quote-first: amexsimoes@gmail.com, subject
  "Riemann-CTT commercial licence".

Store links:

- Payhip store: https://payhip.com/SimoesCTT
- Riemann-CTT research licence: https://payhip.com/b/6zHrs
- SimoesCTT store: https://simoesctt.github.io/store/
- This repository: https://github.com/SimoesCTT/riemann-ctt-api

The code in this repository is source-available for evaluation of
this demo only; see `LICENSE`. It is not open source, and Linux
distributions are expressly not licensed to package or redistribute
it.

© 2026 Americo Simoes (SimoesCTT).
