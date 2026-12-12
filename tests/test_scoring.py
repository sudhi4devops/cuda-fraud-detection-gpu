import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from service.scoring import LIB_DIR, TXN_DTYPE, NativeScorer, load_scorer, score_numpy
from tests.synthetic import synthetic_batch

CPU_LIB = LIB_DIR / "libfraud_cpu.so"
GPU_LIB = LIB_DIR / "libfraud_gpu.so"


def test_dtype_matches_c_struct():
    assert TXN_DTYPE.itemsize == 36  # 5 floats + 4 int32, no padding


def test_numpy_separates_fraud_from_normal():
    t = synthetic_batch(20_000, fraud_rate=0.0)
    normal, _ = score_numpy(t)
    t = synthetic_batch(20_000, fraud_rate=1.0)
    fraud, _ = score_numpy(t)
    assert np.median(fraud) > 0.9 > 0.2 > np.median(normal)


@pytest.mark.skipif(not CPU_LIB.exists(), reason="native library not built")
def test_native_cpu_matches_numpy_reference():
    t = synthetic_batch(50_000)
    ref, ref_flagged = score_numpy(t)
    got, flagged = NativeScorer(CPU_LIB)(t)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
    assert abs(flagged - ref_flagged) <= 2  # float rounding right at the threshold


@pytest.mark.skipif(not GPU_LIB.exists(), reason="CUDA library not built")
def test_gpu_matches_cpu_reference():
    name, scorer = load_scorer(prefer="auto")
    if name != "cuda":
        pytest.skip("no GPU on this runner")
    t = synthetic_batch(1_000_000)
    ref, _ = score_numpy(t)
    got, _ = scorer(t)
    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4)  # --use_fast_math


def test_empty_batch():
    scores, flagged = score_numpy(np.zeros(0, dtype=TXN_DTYPE))
    assert len(scores) == 0 and flagged == 0


def test_api_scores_and_decides():
    from service.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    base = {
        "avg_amount_30d": 200,
        "std_amount_30d": 80,
        "distance_km": 2,
        "seconds_since_last": 9000,
        "txn_count_1h": 1,
        "hour_of_day": 13,
        "merchant_risk": 0,
        "card_present": True,
    }
    body = {
        "transactions": [
            {"id": "ok", "amount": 210, **base},
            {
                "id": "bad",
                "amount": 4500,
                **base | {"txn_count_1h": 14, "card_present": False, "hour_of_day": 3, "merchant_risk": 2},
            },
        ]
    }
    r = client.post("/v1/score", json=body).json()
    decisions = {x["id"]: x["decision"] for x in r["results"]}
    assert decisions == {"ok": "approve", "bad": "review"}
    assert r["flagged"] == 1


def read_metrics(client) -> dict[tuple[str, str], float]:
    r = client.get("/metrics")
    assert r.status_code == 200
    return {
        (sample.name, sample.labels.get("backend", "")): sample.value
        for family in text_string_to_metric_families(r.text)
        for sample in family.samples
        if not sample.labels.get("le")
    }


def test_metrics_after_scoring_a_batch():
    from service.api import BACKEND, app

    client = TestClient(app)
    txn = {
        "avg_amount_30d": 200,
        "std_amount_30d": 80,
        "distance_km": 2,
        "seconds_since_last": 9000,
        "txn_count_1h": 1,
        "hour_of_day": 13,
        "merchant_risk": 0,
        "card_present": True,
    }
    fraud = txn | {"txn_count_1h": 14, "card_present": False, "hour_of_day": 3, "merchant_risk": 2}
    body = {
        "transactions": [{"id": f"ok{i}", "amount": 210, **txn} for i in range(4)]
        + [{"id": "bad", "amount": 4500, **fraud}]
    }
    before = read_metrics(client)
    r = client.post("/v1/score", json=body).json()
    after = read_metrics(client)

    def delta(name):
        return after[(name, BACKEND)] - before.get((name, BACKEND), 0.0)

    assert r["flagged"] == 1
    assert delta("fraud_transactions_scored_total") == 5
    assert delta("fraud_transactions_flagged_total") == 1
    assert delta("fraud_batch_size_count") == 1
    assert delta("fraud_batch_size_sum") == 5
    assert delta("fraud_scoring_duration_seconds_count") == 1
    assert delta("fraud_scoring_duration_seconds_sum") > 0
    assert after[("fraud_backend_info", BACKEND)] == 1


def test_api_validates_input():
    from service.api import app

    client = TestClient(app)
    assert client.post("/v1/score", json={"transactions": []}).status_code == 422


@pytest.mark.skipif(not GPU_LIB.exists(), reason="CUDA library not built")
def test_auto_falls_back_to_cpu_without_gpu():
    import ctypes

    if ctypes.CDLL(str(GPU_LIB)).fraud_gpu_available():
        pytest.skip("GPU present")
    name, _ = load_scorer(prefer="auto")
    assert name == "cpu"
    with pytest.raises(RuntimeError, match="no GPU"):
        load_scorer(prefer="cuda")
