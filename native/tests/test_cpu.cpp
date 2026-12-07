// Native unit tests for the shared model (built and run in CI without a GPU).
#undef NDEBUG  // keep assert() active in Release builds
#include <cassert>
#include <cmath>
#include <cstdio>

#include "fraud_model.h"

static Transaction normal() {
    Transaction t{};
    t.amount = 120.0f;
    t.avg_amount_30d = 110.0f;
    t.std_amount_30d = 40.0f;
    t.distance_km = 3.0f;
    t.seconds_since_last = 7200.0f;
    t.txn_count_1h = 1;
    t.hour_of_day = 14;
    t.merchant_risk = 0;
    t.card_present = 1;
    return t;
}

int main() {
    const ModelWeights w = default_weights();

    Transaction ok = normal();
    float s_ok = score_transaction(ok, w);
    assert(s_ok > 0.0f && s_ok < 0.1f);

    Transaction travel = normal();          // 5,000 km in 1 hour, card present
    travel.distance_km = 5000.0f;
    travel.seconds_since_last = 3600.0f;
    assert(score_transaction(travel, w) > s_ok + 0.2f);

    Transaction burst = normal();           // card testing: many small CNP attempts at night
    burst.txn_count_1h = 12;
    burst.card_present = 0;
    burst.hour_of_day = 3;
    burst.merchant_risk = 2;
    assert(score_transaction(burst, w) > 0.9f);

    Transaction big = normal();             // amount z-score is clamped, so the score stays finite
    big.amount = 1e9f;
    float s_big = score_transaction(big, w);
    assert(std::isfinite(s_big) && s_big <= 1.0f);

    Transaction batch[3] = {ok, travel, burst};
    float scores[3];
    int flagged = -1;
    assert(fraud_score_batch(batch, scores, 3, 0.5f, &flagged) == 0);
    assert(flagged >= 1 && flagged <= 3);
    assert(fraud_score_batch(nullptr, scores, 3, 0.5f, &flagged) == -1);
    assert(fraud_score_batch(batch, scores, 0, 0.5f, &flagged) == 0 && flagged == 0);

    std::printf("native tests passed (backend=%s, normal=%.4f, travel=%.4f, burst=%.4f)\n",
                fraud_backend(), s_ok, score_transaction(travel, w), score_transaction(burst, w));
    return 0;
}
