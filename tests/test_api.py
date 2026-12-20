"""Local tests: model sanity + API surface (no server needed for model)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from reservoir import forecast_and_anomaly


def synthetic(n=400, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 7)
            + 0.05 * rng.normal(size=n))


def test_forecast_accuracy():
    x = synthetic()
    forecast, scores, info = forecast_and_anomaly(x, 24)
    t = 400 + np.arange(24)
    truth = np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 7)
    rmse = float(np.sqrt(np.mean((forecast - truth) ** 2)))
    print(f"forecast RMSE vs noiseless truth: {rmse:.4f} "
          f"(one-step RMSE {info['one_step_rmse']:.4f}, "
          f"feature_dim {info['feature_dim']})")
    assert rmse < 0.1


def test_anomaly_spike():
    x = synthetic()
    x[300] += 3.0
    _, scores, info = forecast_and_anomaly(x, 10)
    peak = int(np.argmax(scores)) + info["anomaly_start_index"]
    print(f"spike at 300, peak score {scores.max():.1f} at index {peak}, "
          f"median score {np.median(scores):.2f}")
    assert peak == 300
    assert scores.max() > info["anomaly_threshold"]


def test_api():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    assert "Riemann-CTT" in client.get("/").text
    demo = client.post("/demo").json()
    print("demo anomaly_indices:", demo["anomaly_indices"],
          "one_step_rmse:", demo["one_step_rmse"])
    assert 220 in demo["anomaly_indices"]
    assert len(demo["forecast"]) == 24
    series = [math.sin(t / 5.0) for t in range(200)]
    ok = client.post("/forecast", json={"series": series, "horizon": 10})
    assert ok.status_code == 200 and len(ok.json()["forecast"]) == 10
    too_long = client.post("/forecast",
                           json={"series": [0.0] * 501, "horizon": 10})
    assert too_long.status_code == 422
    too_short = client.post("/forecast",
                            json={"series": [0.0] * 10, "horizon": 10})
    assert too_short.status_code == 422
    bad_horizon = client.post("/forecast",
                              json={"series": series, "horizon": 51})
    assert bad_horizon.status_code == 422
    # Store links on the demo page and in the upgrade note.
    page = client.get("/").text
    for url in ("https://payhip.com/SimoesCTT",
                "https://payhip.com/b/6zHrs",
                "https://simoesctt.github.io/store/",
                "https://github.com/SimoesCTT/riemann-ctt-api"):
        assert page.count(url) >= 2, url  # header + footer
    upgrade = ok.json()["upgrade"]
    assert upgrade["payhip_store"] == "https://payhip.com/SimoesCTT"
    assert upgrade["own_store"] == "https://simoesctt.github.io/store/"
    assert upgrade["github_repo"].endswith("/riemann-ctt-api")
    # Traffic logger: aggregate counters, no raw IPs anywhere.
    stats_resp = client.get("/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    print("stats:", stats)
    assert stats["total_requests"] >= 8
    assert stats["forecast_calls"] >= 4
    assert stats["errors"] >= 3
    assert stats["unique_visitors"] >= 1
    assert stats["per_endpoint"]["POST /forecast"] >= 4
    assert stats["last_request_at"]
    assert "testclient" not in stats_resp.text
    assert "127.0.0.1" not in stats_resp.text
    print("API checks passed")


if __name__ == "__main__":
    test_forecast_accuracy()
    test_anomaly_spike()
    test_api()
    print("ALL TESTS PASSED")
