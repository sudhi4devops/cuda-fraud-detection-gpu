"""Real-time fraud scoring API. Called by the payments authorisation flow for each batch."""

from __future__ import annotations

import time

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from service.scoring import TXN_DTYPE, load_scorer

BACKEND, SCORER = load_scorer()
app = FastAPI(title="fraud-scoring", version="1.0.0")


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
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "backend": BACKEND,
        "flagged": flagged,
        "elapsed_ms": round(elapsed_ms, 3),
        "results": [
            {"id": t.id, "score": round(float(s), 4), "decision": "review" if s >= batch.threshold else "approve"}
            for t, s in zip(batch.transactions, scores, strict=True)
        ],
    }
