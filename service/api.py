"""Real-time fraud scoring API. Called by the payments authorisation flow for each batch."""

from __future__ import annotations

import time

import numpy as np
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from service.scoring import TXN_DTYPE, load_scorer

BACKEND, SCORER = load_scorer()
app = FastAPI(title="fraud-scoring", version="1.0.0")

# Scoring time only (the kernel / native call), not JSON parsing, so GPU regressions stand out.
SCORE_LATENCY = Histogram(
    "fraud_scoring_duration_seconds",
    "Time spent scoring one batch",
    ["backend"],
    buckets=(0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
BATCH_SIZE = Histogram(
    "fraud_batch_size",
    "Transactions per scoring request",
    ["backend"],
    buckets=(1, 10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000),
)
SCORED = Counter("fraud_transactions_scored_total", "Transactions scored", ["backend"])
FLAGGED = Counter("fraud_transactions_flagged_total", "Transactions flagged for review", ["backend"])
BACKEND_INFO = Gauge("fraud_backend_info", "Scoring backend in use (always 1)", ["backend"])
BACKEND_INFO.labels(BACKEND).set(1)


class Txn(BaseModel):
    id: str
    amount: float = Field(gt=0)
    avg_amount_30d: float = Field(ge=0)
    std_amount_30d: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    seconds_since_last: float = Field(ge=0)
    txn_count_1h: int = Field(ge=0)
    hour_of_day: int = Field(ge=0, le=23)
    merchant_risk: int = Field(ge=0, le=2)
    card_present: bool


class Batch(BaseModel):
    transactions: list[Txn] = Field(min_length=1, max_length=100_000)
    threshold: float = Field(default=0.5, gt=0, lt=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": BACKEND}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/score")
def score(batch: Batch) -> dict:
    arr = np.zeros(len(batch.transactions), dtype=TXN_DTYPE)
    for i, t in enumerate(batch.transactions):
        arr[i] = (
            t.amount,
            t.avg_amount_30d,
            t.std_amount_30d,
            t.distance_km,
            t.seconds_since_last,
            t.txn_count_1h,
            t.hour_of_day,
            t.merchant_risk,
            int(t.card_present),
        )
    start = time.perf_counter()
    scores, flagged = SCORER(arr, batch.threshold)
    elapsed = time.perf_counter() - start
    elapsed_ms = elapsed * 1000
    SCORE_LATENCY.labels(BACKEND).observe(elapsed)
    BATCH_SIZE.labels(BACKEND).observe(len(arr))
    SCORED.labels(BACKEND).inc(len(arr))
    FLAGGED.labels(BACKEND).inc(flagged)
    return {
        "backend": BACKEND,
        "flagged": flagged,
        "elapsed_ms": round(elapsed_ms, 3),
        "results": [
            {"id": t.id, "score": round(float(s), 4), "decision": "review" if s >= batch.threshold else "approve"}
            for t, s in zip(batch.transactions, scores, strict=True)
        ],
    }
