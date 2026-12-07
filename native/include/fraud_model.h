// Fraud risk model shared by the CUDA kernel and the CPU fallback.
// One definition of the maths, compiled for both targets, so GPU and CPU scores always agree.
#pragma once

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define FRAUD_HD __host__ __device__ __forceinline__
#else
#define FRAUD_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Plain-old-data layout so batches can be copied straight from Python/NumPy (structured arrays).
typedef struct {
    float amount;             // transaction amount (QAR)
    float avg_amount_30d;     // customer's 30-day average
    float std_amount_30d;     // customer's 30-day standard deviation
    float distance_km;        // distance from the customer's usual location
    float seconds_since_last; // time since the previous card transaction
    int32_t txn_count_1h;     // transactions on this card in the last hour
    int32_t hour_of_day;      // 0-23, local time
    int32_t merchant_risk;    // 0 = low, 1 = medium, 2 = high-risk merchant category
    int32_t card_present;     // 1 = chip/contactless, 0 = card-not-present (e-commerce)
} Transaction;

typedef struct {
    float bias;
    float w_amount_z;
    float w_velocity;
    float w_impossible_travel;
    float w_night;
    float w_merchant;
    float w_card_not_present;
    float w_distance;
} ModelWeights;

// Default weights (illustrative; in production they come from the trained model artefact).
FRAUD_HD ModelWeights default_weights(void) {
    ModelWeights w = {-4.0f, 0.9f, 0.6f, 3.0f, 0.8f, 0.9f, 0.7f, 0.4f};
    return w;
}

// Returns a fraud probability in [0, 1].
FRAUD_HD float score_transaction(const Transaction t, const ModelWeights w) {
    float sd = t.std_amount_30d > 1.0f ? t.std_amount_30d : 1.0f;
    float amount_z = (t.amount - t.avg_amount_30d) / sd;
    if (amount_z < 0.0f) amount_z = 0.0f;
    if (amount_z > 10.0f) amount_z = 10.0f;

    float velocity = t.txn_count_1h > 3 ? (float)(t.txn_count_1h - 3) : 0.0f;
    if (velocity > 10.0f) velocity = 10.0f;

    // > 900 km/h between two card-present transactions is physically impossible
    float hours = t.seconds_since_last / 3600.0f;
    float speed = hours > 0.0f ? t.distance_km / hours : 0.0f;
    float impossible_travel = (t.card_present && speed > 900.0f) ? 1.0f : 0.0f;

    float night = (t.hour_of_day >= 1 && t.hour_of_day <= 5) ? 1.0f : 0.0f;
    float distance = log1pf(t.distance_km) / 5.0f;

    float z = w.bias
            + w.w_amount_z * amount_z
            + w.w_velocity * velocity
            + w.w_impossible_travel * impossible_travel
            + w.w_night * night
            + w.w_merchant * (float)t.merchant_risk
            + w.w_card_not_present * (float)(1 - t.card_present)
            + w.w_distance * distance;
    return 1.0f / (1.0f + expf(-z));
}

// C API exported by both libfraud_cpu.so and libfraud_gpu.so
int fraud_score_batch(const Transaction* txns, float* scores, int n, float threshold, int* flagged);
const char* fraud_backend(void);

#ifdef __cplusplus
}
#endif
