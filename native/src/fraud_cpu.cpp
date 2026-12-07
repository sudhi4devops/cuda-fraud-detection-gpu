// CPU implementation: used when no GPU is present, and as the reference the GPU is tested against.
#include "fraud_model.h"

extern "C" int fraud_score_batch(const Transaction* txns, float* scores, int n, float threshold, int* flagged) {
    if (n < 0 || (n > 0 && (txns == nullptr || scores == nullptr))) return -1;
    const ModelWeights w = default_weights();
    int count = 0;
    for (int i = 0; i < n; ++i) {
        scores[i] = score_transaction(txns[i], w);
        count += scores[i] >= threshold;
    }
    if (flagged) *flagged = count;
    return 0;
}

extern "C" const char* fraud_backend(void) { return "cpu"; }
