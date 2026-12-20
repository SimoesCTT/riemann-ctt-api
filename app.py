"""Riemann-CTT Reservoir — free demo API.

Single-reservoir mode of the Riemann-CTT Reservoir (v0.8.1) behind a
small HTTP API. Free demo limits: 500 points, horizon 50, per-IP rate
limit. Paid API keys (Stripe) and the Ensemble accuracy mode are not
part of this demo; commercial use needs a licence (see README/LICENSE).

Copyright (c) 2026 Americo Simoes (SimoesCTT).
"""
import hashlib
import hmac
import json
import math
import secrets
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from reservoir import forecast_and_anomaly

MAX_POINTS = 500
MIN_POINTS = 60
MAX_HORIZON = 50
RATE_LIMIT = 30          # requests per window per IP
RATE_WINDOW = 3600       # seconds

LINKS = {
    "payhip_store": "https://payhip.com/SimoesCTT",
    "research_licence": "https://payhip.com/b/6zHrs",
    "own_store": "https://simoesctt.github.io/store/",
    "github_repo": "https://github.com/SimoesCTT/riemann-ctt-api",
}

UPGRADE = {
    "note": "Free demo: Single reservoir, 500 points, horizon 50. "
            "Paid API keys via Stripe (longer series, Ensemble mode, "
            "higher limits) are coming.",
    "research_licence": LINKS["research_licence"],
    "payhip_store": LINKS["payhip_store"],
    "own_store": LINKS["own_store"],
    "github_repo": LINKS["github_repo"],
    "commercial_licence": "quote-first: amexsimoes@gmail.com, "
                          "subject 'Riemann-CTT commercial licence'",
}

app = FastAPI(title="Riemann-CTT Reservoir demo API", version="0.2.0")
_hits = defaultdict(deque)

# --- Traffic logger -------------------------------------------------------
# In-memory aggregate counters only. Visitor IPs are never stored or
# logged raw: each IP is HMAC-SHA256 hashed with a random per-process
# secret and only the digest is kept (for the unique-visitor count), so
# digests cannot be reversed by dictionary attack and die with the
# process. Counters reset whenever the service restarts or wakes from
# sleep (Render free tier has no persistent disk); /stats says so.
_STARTED_AT = datetime.now(timezone.utc)
_IP_SECRET = secrets.token_bytes(32)
_traffic = {
    "total_requests": 0,
    "forecast_calls": 0,
    "errors": 0,
    "per_endpoint": Counter(),
    "per_day": Counter(),
    "unique_ip_hashes": set(),
    "last_request_at": None,
}


def _client_ip(request: Request) -> str:
    # Render sits behind a proxy; the first X-Forwarded-For hop is the
    # visitor. Fall back to the direct peer for local runs.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _ip_hash(ip: str) -> str:
    return hmac.new(_IP_SECRET, ip.encode(), hashlib.sha256).hexdigest()


@app.middleware("http")
async def traffic_logger(request: Request, call_next):
    started = time.perf_counter()
    now = datetime.now(timezone.utc)
    # Route is not resolved yet at middleware entry; match the known
    # paths directly (also bounds counter cardinality for junk URLs).
    endpoint = request.url.path if request.url.path in {
        "/", "/health", "/stats", "/forecast", "/demo"} else "unmatched"
    ip_hash = _ip_hash(_client_ip(request))
    # Count on entry so a /stats response includes its own request;
    # errors are counted once the status is known.
    _traffic["total_requests"] += 1
    _traffic["per_endpoint"][f"{request.method} {endpoint}"] += 1
    _traffic["per_day"][now.date().isoformat()] += 1
    _traffic["unique_ip_hashes"].add(ip_hash)
    _traffic["last_request_at"] = now
    if request.method == "POST" and endpoint == "/forecast":
        _traffic["forecast_calls"] += 1
    response = await call_next(request)
    if response.status_code >= 400:
        _traffic["errors"] += 1
    # One structured line per request on stdout; Render captures logs.
    print(json.dumps({
        "ts": now.isoformat(),
        "method": request.method,
        "path": request.url.path,
        "endpoint": endpoint,
        "status": response.status_code,
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "ip_hash": ip_hash[:12],
    }), flush=True)
    return response


@app.get("/stats")
def stats():
    """Public aggregate traffic summary. No IPs, hashed or otherwise."""
    now = datetime.now(timezone.utc)
    last = _traffic["last_request_at"]
    return {
        "total_requests": _traffic["total_requests"],
        "forecast_calls": _traffic["forecast_calls"],
        "errors": _traffic["errors"],
        "unique_visitors": len(_traffic["unique_ip_hashes"]),
        "per_endpoint": dict(sorted(_traffic["per_endpoint"].items())),
        "per_day_utc": dict(sorted(_traffic["per_day"].items())),
        "last_request_at": last.isoformat() if last else None,
        "started_at": _STARTED_AT.isoformat(),
        "uptime_seconds": round((now - _STARTED_AT).total_seconds(), 1),
        "note": "In-memory counters since this process started; they "
                "reset on restart/sleep (Render free tier, no disk). "
                "Visitor IPs are hashed, never stored or shown raw.",
        "links": LINKS,
    }


def rate_limited(ip: str) -> bool:
    now = time.time()
    q = _hits[ip]
    while q and q[0] < now - RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": message, "upgrade": UPGRADE})


class ForecastRequest(BaseModel):
    series: list
    horizon: int = 24


def run_forecast(series, horizon):
    if not isinstance(series, list) or not series:
        return error(422, "series must be a non-empty list of numbers")
    if len(series) < MIN_POINTS:
        return error(422, f"series needs at least {MIN_POINTS} points "
                          f"(got {len(series)})")
    if len(series) > MAX_POINTS:
        return error(422, f"free demo limit is {MAX_POINTS} points "
                          f"(got {len(series)}); paid keys lift this")
    try:
        values = [float(v) for v in series]
    except (TypeError, ValueError):
        return error(422, "series must contain only numbers")
    if not all(math.isfinite(v) for v in values):
        return error(422, "series must contain only finite numbers")
    if horizon < 1 or horizon > MAX_HORIZON:
        return error(422, f"horizon must be 1..{MAX_HORIZON} on the free demo")
    forecast, scores, info = forecast_and_anomaly(values, horizon)
    start = info["anomaly_start_index"]
    anomalies = [int(start + i) for i, s in enumerate(scores)
                 if s > info["anomaly_threshold"]]
    return {
        "model": "Riemann-CTT Reservoir v0.8.1, Single mode "
                 "(1 reservoir, fixed lambda=1e-3)",
        "points": len(values),
        "horizon": horizon,
        "forecast": [round(float(v), 6) for v in forecast],
        "anomaly_scores": [round(float(s), 4) for s in scores],
        "anomaly_start_index": start,
        "anomaly_threshold": info["anomaly_threshold"],
        "anomaly_indices": anomalies,
        "one_step_rmse": round(info["one_step_rmse"], 6),
        "upgrade": UPGRADE,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "riemann-ctt-reservoir-single"}


@app.post("/forecast")
def forecast(req: ForecastRequest, request: Request):
    if rate_limited(request.client.host if request.client else "unknown"):
        return error(429, f"rate limit: {RATE_LIMIT} requests/hour/IP "
                          "on the free demo")
    return run_forecast(req.series, req.horizon)


@app.post("/demo")
def demo(request: Request):
    """Built-in sample: two-sine series with one injected spike."""
    if rate_limited(request.client.host if request.client else "unknown"):
        return error(429, f"rate limit: {RATE_LIMIT} requests/hour/IP "
                          "on the free demo")
    import random
    rng = random.Random(7)
    series = [math.sin(2 * math.pi * t / 24)
              + 0.3 * math.sin(2 * math.pi * t / 7)
              + 0.05 * rng.gauss(0, 1) for t in range(400)]
    series[220] += 3.0
    result = run_forecast(series, 24)
    if isinstance(result, dict):
        result["sample"] = ("sin(2pi t/24)+0.3*sin(2pi t/7)+noise, "
                            "spike +3.0 at index 220")
        result["series"] = [round(v, 6) for v in series]
    return result


DEMO_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Riemann-CTT Reservoir — free demo</title>
<style>body{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;
padding:0 1em;line-height:1.5}textarea{width:100%;height:7em}
button{padding:.5em 1.2em;margin-right:.5em}canvas{width:100%;border:1px solid #ccc}
.small{color:#555;font-size:.9em}nav a{margin-right:1em}</style></head><body>
<h1>Riemann-CTT Reservoir — free demo</h1>
<nav>
<a href="https://payhip.com/b/6zHrs">Research licence</a>
<a href="https://payhip.com/SimoesCTT">Payhip store</a>
<a href="https://simoesctt.github.io/store/">SimoesCTT store</a>
<a href="https://github.com/SimoesCTT/riemann-ctt-api">GitHub repo</a>
</nav>
<p>One reservoir whose resonator frequencies follow the distribution of
Riemann zeta-zero heights, forcing a spectral vorticity field; only a
ridge readout trains. This is the <b>Single</b> mode of v0.8.1.
Results are task-dependent — try it on your own series.
Free demo: up to 500 points, horizon up to 50.</p>
<p><button onclick="runDemo()">Run sample</button>
<button onclick="runCustom()">Forecast my series</button>
<label>Horizon <input id="horizon" type="number" value="24" min="1" max="50"></label></p>
<textarea id="series" placeholder="Paste numbers separated by commas, spaces or newlines (at least 60)"></textarea>
<canvas id="chart" width="780" height="320"></canvas>
<pre id="out"></pre>
<p class="small">Paid API keys via Stripe (longer series, Ensemble mode)
are coming. Research licence:
<a href="https://payhip.com/b/6zHrs">payhip.com/b/6zHrs</a> ·
<a href="https://payhip.com/SimoesCTT">Payhip store</a> ·
<a href="https://simoesctt.github.io/store/">SimoesCTT store</a> ·
<a href="https://github.com/SimoesCTT/riemann-ctt-api">GitHub repo</a>.
Commercial use needs a written licence — see the repository README.
&copy; 2026 Americo Simoes (SimoesCTT).</p>
<script>
let lastSeries=[];
function draw(series,forecast,anomalies,start){
 const c=document.getElementById('chart'),x=c.getContext('2d');
 x.clearRect(0,0,c.width,c.height);
 const all=series.concat(forecast),n=all.length;
 let lo=Math.min(...all),hi=Math.max(...all); if(hi==lo){hi+=1;lo-=1;}
 const px=i=>10+i/(n-1)*(c.width-20), py=v=>c.height-10-(v-lo)/(hi-lo)*(c.height-20);
 x.strokeStyle='#333';x.beginPath();
 series.forEach((v,i)=>i?x.lineTo(px(i),py(v)):x.moveTo(px(i),py(v)));x.stroke();
 x.strokeStyle='#c00';x.beginPath();
 x.moveTo(px(series.length-1),py(series[series.length-1]));
 forecast.forEach((v,i)=>x.lineTo(px(series.length+i),py(v)));x.stroke();
 x.fillStyle='#e80';
 anomalies.forEach(i=>{x.beginPath();x.arc(px(i),py(series[i]),4,0,7);x.fill();});
}
async function show(resp,series){
 const d=await resp.json();
 document.getElementById('out').textContent=JSON.stringify(
   {one_step_rmse:d.one_step_rmse,anomaly_indices:d.anomaly_indices,
    forecast:d.forecast,error:d.error},null,1);
 if(d.forecast)draw(series,d.forecast,d.anomaly_indices||[],d.anomaly_start_index);
}
async function runDemo(){
 const r=await fetch('/demo',{method:'POST'});
 const d=await r.clone().json();
 show(r,d.series||[]);
}
async function runCustom(){
 const vals=document.getElementById('series').value.split(/[\\s,;]+/)
   .filter(s=>s.length).map(Number);
 const h=+document.getElementById('horizon').value;
 const r=await fetch('/forecast',{method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({series:vals,horizon:h})});
 show(r,vals);
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return DEMO_PAGE
