"""Compare backends on synthetic batches. Run on a GPU node to see the CUDA speed-up:

python bench/benchmark.py --sizes 10000 100000 1000000 5000000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from service.scoring import load_scorer, score_numpy  # noqa: E402
from tests.synthetic import synthetic_batch  # noqa: E402


def timeit(fn, txns, repeat=5) -> float:
    fn(txns)  # warm-up (CUDA context creation, page faults)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(txns)
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    args = ap.parse_args()

    backends = {"numpy": score_numpy}
    for name in ("cpu", "cuda"):
        try:
            found, scorer = load_scorer(prefer=name)
            if found == name:
                backends[name] = scorer
        except RuntimeError:
            pass

    print(f"{'batch':>10} " + " ".join(f"{b + ' ms':>12}" for b in backends) + "   txns/s (fastest)")
    for n in args.sizes:
        txns = synthetic_batch(n)
        times = {b: timeit(fn, txns) for b, fn in backends.items()}
        fastest = min(times.values())
        print(f"{n:>10} " + " ".join(f"{t:>12.2f}" for t in times.values()) + f"   {n / (fastest / 1000):,.0f}")


if __name__ == "__main__":
    main()
