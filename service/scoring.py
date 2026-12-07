"""Batch fraud scoring with automatic backend selection: CUDA GPU -> native CPU -> NumPy.

All three implement the same model (native/include/fraud_model.h); tests assert they agree.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

TXN_DTYPE = np.dtype(
    [
        ("amount", np.float32),
        ("avg_amount_30d", np.float32),
        ("std_amount_30d", np.float32),
        ("distance_km", np.float32),
        ("seconds_since_last", np.float32),
        ("txn_count_1h", np.int32),
        ("hour_of_day", np.int32),
        ("merchant_risk", np.int32),
        ("card_present", np.int32),
    ],
    align=True,
)

WEIGHTS = {
    "bias": -4.0,
    "amount_z": 0.9,
    "velocity": 0.6,
    "impossible_travel": 3.0,
    "night": 0.8,
    "merchant": 0.9,
    "card_not_present": 0.7,
    "distance": 0.4,
}

LIB_DIR = Path(os.getenv("FRAUD_LIB_DIR", Path(__file__).resolve().parent.parent / "build"))


def score_numpy(txns: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, int]:
    """Vectorised reference implementation."""
    w = WEIGHTS
    std = np.maximum(txns["std_amount_30d"], 1.0)
    amount_z = np.clip((txns["amount"] - txns["avg_amount_30d"]) / std, 0.0, 10.0)
    velocity = np.clip(txns["txn_count_1h"] - 3, 0, 10).astype(np.float32)
    hours = txns["seconds_since_last"] / 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(hours > 0, txns["distance_km"] / hours, 0.0)
    travel = ((txns["card_present"] == 1) & (speed > 900.0)).astype(np.float32)
    night = ((txns["hour_of_day"] >= 1) & (txns["hour_of_day"] <= 5)).astype(np.float32)
    distance = np.log1p(txns["distance_km"]) / 5.0
    z = (
        w["bias"]
        + w["amount_z"] * amount_z
        + w["velocity"] * velocity
        + w["impossible_travel"] * travel
        + w["night"] * night
        + w["merchant"] * txns["merchant_risk"]
        + w["card_not_present"] * (1 - txns["card_present"])
        + w["distance"] * distance
    )
    scores = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return scores, int((scores >= threshold).sum())


class NativeScorer:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.fraud_score_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.fraud_score_batch.restype = ctypes.c_int
        self.lib.fraud_backend.restype = ctypes.c_char_p
        self.name = self.lib.fraud_backend().decode()

    def __call__(self, txns: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, int]:
        txns = np.ascontiguousarray(txns, dtype=TXN_DTYPE)
        scores = np.empty(len(txns), dtype=np.float32)
        flagged = ctypes.c_int(0)
        rc = self.lib.fraud_score_batch(
            txns.ctypes.data, scores.ctypes.data, len(txns), threshold, ctypes.byref(flagged)
        )
        if rc != 0:
            raise RuntimeError(f"{self.name} scorer failed with code {rc}")
        return scores, flagged.value


def load_scorer(prefer: str | None = None):
    """Return (name, scorer). Order: cuda, cpu (native), numpy."""
    prefer = prefer or os.getenv("FRAUD_BACKEND", "auto")
    gpu = LIB_DIR / "libfraud_gpu.so"
    cpu = LIB_DIR / "libfraud_cpu.so"
    if prefer in ("auto", "cuda") and gpu.exists():
        lib = ctypes.CDLL(str(gpu))
        if lib.fraud_gpu_available():
            return "cuda", NativeScorer(gpu)
        if prefer == "cuda":
            raise RuntimeError("CUDA requested but no GPU is available")
    if prefer in ("auto", "cpu") and cpu.exists():
        return "cpu", NativeScorer(cpu)
    return "numpy", score_numpy
