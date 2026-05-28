#ifndef STREAMING_COVERAGE_H
#define STREAMING_COVERAGE_H

#include <vector>
#include <utility>

using namespace std;

using ll = long long;

// Greedy maximum k-set coverage
pair<vector<ll>, vector<vector<ll>>> greedy_max_k_coverage(
    const vector<vector<ll>>& sets,
    ll k_select
);

pair<vector<ll>, vector<vector<ll>>> threshold_streaming_max_k_coverage_no_post(
    const vector<vector<ll>>& sets,
    ll k_select,
    double z
);

pair<vector<ll>, vector<vector<ll>>> threshold_guessing_max_k_coverage_no_post(
    const vector<vector<ll>>& sets,
    ll k_select
);

pair<vector<ll>, vector<vector<ll>>> low_space_coverage(
    const vector<vector<ll>>& sets,
    ll k_select,
    double eps = 0.1
);

#endif // STREAMING_COVERAGE_H