import numpy as np

from service.scoring import TXN_DTYPE


def synthetic_batch(n: int, seed: int = 7, fraud_rate: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.zeros(n, dtype=TXN_DTYPE)
    t["avg_amount_30d"] = rng.uniform(50, 800, n)
    t["std_amount_30d"] = t["avg_amount_30d"] * rng.uniform(0.2, 0.6, n)
    t["amount"] = np.maximum(1, rng.normal(t["avg_amount_30d"], t["std_amount_30d"]))
    t["distance_km"] = rng.exponential(8, n)
    t["seconds_since_last"] = rng.exponential(20_000, n)
    t["txn_count_1h"] = rng.poisson(1, n)
    t["hour_of_day"] = rng.integers(0, 24, n)
    t["merchant_risk"] = rng.choice([0, 1, 2], n, p=[0.8, 0.15, 0.05])
    t["card_present"] = rng.choice([0, 1], n, p=[0.35, 0.65])
    fraud = rng.random(n) < fraud_rate
    t["amount"][fraud] *= rng.uniform(4, 12, fraud.sum())
    t["txn_count_1h"][fraud] += rng.integers(5, 15, fraud.sum())
    t["card_present"][fraud] = 0
    return t
