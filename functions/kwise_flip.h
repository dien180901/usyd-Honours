#ifndef KWISE_FLIP_H
#define KWISE_FLIP_H

#include <vector>
#include <optional>

using namespace std;
using ll = long long;

struct FlipInfo {
    long long prime;
    vector<long long> coeffs;
    long long threshold;

    unsigned int seed;
    bool used_seed;

    double target_flip_prob;
    double actual_flip_prob;

    double target_correct_prob;
    double actual_correct_prob;
};

struct FlipResult {
    vector<int> noisy_predictions;
    vector<int> flip_bits;


    vector<long long> random_values;

    FlipInfo info;
};

long long eval_poly(
    const vector<long long>& coeffs,
    long long x,
    long long prime
);

FlipResult flip_predictions_kwise(
    const vector<int>& predictions,
    double epsilon,
    int k,
    optional<unsigned int> seed = nullopt
);

struct DeterministicPredictionResult {
    vector<int> predictions_flat;
    vector<vector<int>> predictions_by_set;
    vector<pair<ll,ll>> positions;   // (set_index, element)
};

DeterministicPredictionResult generate_deterministic_predictions(
    const vector<vector<ll>>& sets,
    const vector<ll>& solution_indices
);


vector<long long> set_flip_distribution(
    const vector<vector<long long>>& sets,
    const vector<int>& clean_predictions,
    const vector<int>& noisy_predictions
);

#endif

