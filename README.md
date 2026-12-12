# GPU Fraud Detection: CUDA C++ Scoring Engine on AKS

![ci](https://github.com/sudhi4devops/cuda-fraud-detection-gpu/actions/workflows/ci.yml/badge.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
![AKS](https://img.shields.io/badge/AKS-GPU%20node%20pool-326CE5?logo=kubernetes)

Real-time card-fraud risk scoring with a **CUDA kernel** that scores a whole batch of transactions in
parallel, one GPU thread per transaction. It falls back automatically to a **native C++** library, then
**NumPy**, when no GPU is present. All three run **the same model code** and are tested to give the same
answers. The platform side is a **GPU node pool on AKS**, the NVIDIA device plugin via GitOps, and hardened
GPU workloads.

## How it works

```mermaid
flowchart LR
  AUTH[Card authorisation flow] -->|batch of transactions| API[fraud-scoring API]
  API --> SEL{backend}
  SEL -->|GPU present| GPU[libfraud_gpu.so<br/>CUDA kernel: 1 thread / txn<br/>shared-memory reduction<br/>async stream copies]
  SEL -->|no GPU| CPU[libfraud_cpu.so<br/>C++17, -O3]
  SEL -->|no native lib| NP[NumPy reference]
  GPU & CPU & NP --> M[[fraud_model.h<br/>one model, compiled for host + device]]
  API -->|score ≥ threshold| REV[review queue]
  API -->|else| OK[approve]
```

**Signals in the model:** amount z-score against the customer's 30-day profile, transaction velocity (card
testing), **impossible travel** (over 900 km/h between card-present transactions), night-time activity,
merchant-category risk, card-not-present, and distance from the usual location. The weights are
illustrative; in production they come from a trained model artefact.

## CUDA engineering

- **Single source of truth.** `score_transaction()` is a `__host__ __device__` function in
  `fraud_model.h`, so the GPU kernel and the CPU library compile the same maths.
- **One kernel launch per batch.** Each thread scores one transaction, and a **shared-memory tree reduction**
  counts flagged transactions per block, combined with one `atomicAdd` per block instead of one per thread.
- **Stream-ordered memory.** `cudaMallocAsync` / `cudaMemcpyAsync` / `cudaFreeAsync` on a dedicated stream,
  with every CUDA call checked.
- **Fat binary** for T4 (sm_75, AKS `NCasT4_v3`), A100 (sm_80), A10 (sm_86) and H100 (sm_90).
- **POD struct layout** shared with NumPy structured arrays (36 bytes, tested), so batches go from Python to
  the GPU with **zero conversion**.

## Platform

| Piece | File |
|---|---|
| AKS GPU node pool: T4, **tainted**, autoscale **0–4** so idle GPUs cost nothing | `terraform/gpu-node-pool.tf` |
| NVIDIA device plugin installed by Argo CD (GitOps) | `k8s/nvidia-device-plugin.yaml` |
| Deployment requesting `nvidia.com/gpu: 1`, toleration + node selector, non-root, read-only FS, PDB | `k8s/deployment.yaml` |
| Multi-stage image: `nvcc` build stage, CUDA **runtime** base for the final image | `Dockerfile` |
| `FRAUD_BACKEND=cuda` in production fails fast if the GPU is missing, rather than silently running slower | `service/scoring.py` |

## CI (no GPU needed)

| Job | What it proves |
|---|---|
| C++ build & `ctest` | Model behaviour: normal vs impossible travel vs card-testing burst; clamping; null and empty input |
| **nvcc compile** in `nvidia/cuda:12.6.3-devel` with warnings as errors, `cuobjdump` lists all 4 architectures | The CUDA code builds for every target GPU |
| pytest | Native C++ matches NumPy within 1e-4 over 50,000 transactions; auto-fallback to CPU when the GPU library is present but no GPU exists; API decisions; `/metrics` after scoring a batch |
| Image build + smoke test | Container starts and serves |
| kubeconform + policy gate | Manifests are valid and pass the [bank guardrails](https://github.com/sudhi4devops/devsecops-policy-as-code) |

The GPU-vs-CPU parity test (1M transactions) runs automatically wherever a GPU is available.

## Metrics

`GET /metrics` exposes Prometheus metrics (the pod is already annotated `prometheus.io/scrape: "true"`).
Every series carries a `backend` label (`cuda`, `cpu` or `numpy`).

| Metric | Type | Use |
|---|---|---|
| `fraud_scoring_duration_seconds` | histogram | Time in the scorer per batch (kernel or native call only) |
| `fraud_batch_size` | histogram | Transactions per request, to tune batching upstream |
| `fraud_transactions_scored_total` | counter | Throughput |
| `fraud_transactions_flagged_total` | counter | Transactions sent to review; flag rate = flagged / scored |
| `fraud_backend_info` | gauge | Which backend this pod is running on |

Alert ideas:

```yaml
- alert: FraudScoringSlow          # p99 scoring time above the authorisation budget
  expr: histogram_quantile(0.99, sum by (le, backend) (rate(fraud_scoring_duration_seconds_bucket[5m]))) > 0.05
  for: 10m
- alert: FraudScoringNotOnGpu      # a pod fell back to CPU in production
  expr: max by (pod) (fraud_backend_info{backend!="cuda"}) == 1
  for: 5m
- alert: FraudFlagRateSpike        # card-testing attack, or a bad model / threshold release
  expr: sum(rate(fraud_transactions_flagged_total[15m])) / sum(rate(fraud_transactions_scored_total[15m])) > 0.05
  for: 15m
```

## Benchmark

```bash
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DFRAUD_ENABLE_CUDA=ON && cmake --build build -j
python bench/benchmark.py --sizes 100000 1000000 5000000
```

The CI job publishes the CPU numbers to its run summary. On a 2-vCPU cloud VM the native C++ path scored
about **38 million transactions per second** for a 1M batch. Run the same command on a GPU node to compare
the CUDA backend.

## Run locally

```bash
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
pip install -r requirements-dev.txt && pytest
uvicorn service.api:app
```

## License

MIT
