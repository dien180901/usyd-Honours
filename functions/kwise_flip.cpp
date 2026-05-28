#include "kwise_flip.h"

#include <random>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

using namespace std;

static const long long PRIME = 2305843009213693951LL; // 2^61 - 1

long long mod_mul(long long a, long long b, long long mod) {
    return (__int128)a * b % mod;
}

long long eval_poly(
    const vector<long long>& coeffs,
    long long x,
    long long prime
) {
    long long value = 0;

    for (int i = (int)coeffs.size() - 1; i >= 0; --i) {
        value = (mod_mul(value, x, prime) + coeffs[i]) % prime;
    }

    return value;
}

FlipResult flip_predictions_kwise(
    const vector<int>& predictions,
    double epsilon,
    int k,
    optional<unsigned int> seed
) {
    if (k <= 0) {
        throw invalid_argument("k must be positive");
    }

    long long n = (long long)predictions.size();

    FlipResult result;

    // store seed info
    result.info.used_seed = seed.has_value();
    result.info.seed = seed.value_or(0);

    if (n == 0) {
        result.info.prime = PRIME;
        result.info.threshold = 0;
        result.info.target_flip_prob = 0.5 - epsilon;
        result.info.actual_flip_prob = 0.5 - epsilon;
        result.info.target_correct_prob = 0.5 + epsilon;
        result.info.actual_correct_prob = 0.5 + epsilon;
        return result;
    }

    mt19937_64 rng;

    if (seed.has_value()) {
        rng.seed(seed.value());
    } else {
        random_device rd;
        unsigned int generated_seed = rd();
        rng.seed(generated_seed);

        result.info.seed = generated_seed;
        result.info.used_seed = false;
    }

    uniform_int_distribution<long long> dist(0, PRIME - 1);

    vector<long long> coeffs(k);

    for (int i = 0; i < k; ++i) {
        coeffs[i] = dist(rng);
    }

    double p_flip = 0.5 - epsilon;

    long long threshold =
        (long long)(p_flip * (long double)PRIME + 0.5L);

    threshold = max(0LL, min(threshold, PRIME));

    result.noisy_predictions.reserve((size_t)n);
    result.flip_bits.reserve((size_t)n);
    result.random_values.reserve((size_t)n);

    for (long long i = 0; i < n; ++i) {
        int bit = predictions[(size_t)i];

        long long y = eval_poly(coeffs, i + 1, PRIME);

        int flip = (y < threshold) ? 1 : 0;

        result.random_values.push_back(y);   // raw random value
        result.flip_bits.push_back(flip);    // actual random bit used
        result.noisy_predictions.push_back(bit ^ flip);
    }

    double actual_flip_prob =
        (double)((long double)threshold / PRIME);

    result.info.prime = PRIME;
    result.info.coeffs = std::move(coeffs);
    result.info.threshold = threshold;
    result.info.target_flip_prob = p_flip;
    result.info.actual_flip_prob = actual_flip_prob;
    result.info.target_correct_prob = 0.5 + epsilon;
    result.info.actual_correct_prob = 1.0 - actual_flip_prob;

    return result;
}
DeterministicPredictionResult generate_deterministic_predictions(
    const vector<vector<ll>>& sets,
    const vector<ll>& solution_indices
) {
    DeterministicPredictionResult result;

    vector<char> in_solution(sets.size(), false);

    for (ll idx : solution_indices) {
        if (idx >= 0 && idx < (ll)sets.size()) {
            in_solution[(size_t)idx] = true;
        }
    }

    result.predictions_by_set.reserve(sets.size());

    size_t total_edges = 0;
    for (const auto& S : sets) {
        total_edges += S.size();
    }

    result.predictions_flat.reserve(total_edges);
    result.positions.reserve(total_edges);

    for (ll i = 0; i < (ll)sets.size(); ++i) {
        const auto& Si = sets[(size_t)i];

        int bit = in_solution[(size_t)i] ? 1 : 0;

        vector<int> row;
        row.reserve(Si.size());

        for (ll e : Si) {
            row.push_back(bit);
            result.predictions_flat.push_back(bit);
            result.positions.push_back({i, e});
        }

        result.predictions_by_set.push_back(std::move(row));
    }

    return result;
}


vector<long long> set_flip_distribution(
    const vector<vector<long long>>& sets,
    const vector<int>& clean_predictions,
    const vector<int>& noisy_predictions
) {
    vector<long long> buckets(10, 0);

    size_t pos = 0;

    for (size_t i = 0; i < sets.size(); ++i) {
        long long total = (long long)sets[i].size();

        if (total == 0) continue;

        long long flips = 0;

        for (size_t j = 0; j < sets[i].size(); ++j) {
            if (pos < clean_predictions.size() &&
                pos < noisy_predictions.size() &&
                clean_predictions[pos] != noisy_predictions[pos]) {
                ++flips;
            }

            ++pos;
        }

        double ratio =
            (double)flips / (double)total;

        int bucket =
            (int)(ratio * 10.0);

        if (bucket >= 10) bucket = 9;
        if (bucket < 0) bucket = 0;

        buckets[bucket]++;
    }

    return buckets;
}