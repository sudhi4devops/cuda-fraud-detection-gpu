// GPU implementation: one thread per transaction, a block-level reduction counts flagged
// transactions without a second pass, and a single kernel launch scores the whole batch.
#include <cstdio>
#include <cuda_runtime.h>

#include "fraud_model.h"

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err_ = (call);                                                         \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                    __LINE__);                                                             \
            return -2;                                                                     \
        }                                                                                  \
    } while (0)

constexpr int kBlockSize = 256;

__global__ void score_kernel(const Transaction* __restrict__ txns, float* __restrict__ scores, int n,
                             float threshold, int* __restrict__ flagged_total) {
    __shared__ int block_flagged[kBlockSize];
    const ModelWeights w = default_weights();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int flagged = 0;
    if (i < n) {
        float s = score_transaction(txns[i], w);
        scores[i] = s;
        flagged = s >= threshold;
    }
    block_flagged[threadIdx.x] = flagged;
    __syncthreads();

    // tree reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) block_flagged[threadIdx.x] += block_flagged[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0 && block_flagged[0] > 0) atomicAdd(flagged_total, block_flagged[0]);
}

extern "C" int fraud_score_batch(const Transaction* txns, float* scores, int n, float threshold, int* flagged) {
    if (n < 0 || (n > 0 && (txns == nullptr || scores == nullptr))) return -1;
    if (n == 0) {
        if (flagged) *flagged = 0;
        return 0;
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    Transaction* d_txns = nullptr;
    float* d_scores = nullptr;
    int* d_flagged = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_txns, sizeof(Transaction) * n, stream));
    CUDA_CHECK(cudaMallocAsync(&d_scores, sizeof(float) * n, stream));
    CUDA_CHECK(cudaMallocAsync(&d_flagged, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(d_flagged, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_txns, txns, sizeof(Transaction) * n, cudaMemcpyHostToDevice, stream));

    int blocks = (n + kBlockSize - 1) / kBlockSize;
    score_kernel<<<blocks, kBlockSize, 0, stream>>>(d_txns, d_scores, n, threshold, d_flagged);
    CUDA_CHECK(cudaGetLastError());

    int h_flagged = 0;
    CUDA_CHECK(cudaMemcpyAsync(scores, d_scores, sizeof(float) * n, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_flagged, d_flagged, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(d_txns, stream));
    CUDA_CHECK(cudaFreeAsync(d_scores, stream));
    CUDA_CHECK(cudaFreeAsync(d_flagged, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));

    if (flagged) *flagged = h_flagged;
    return 0;
}

extern "C" const char* fraud_backend(void) { return "cuda"; }

// Reports whether a usable GPU is present, so the service can fall back to the CPU library.
extern "C" int fraud_gpu_available(void) {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
