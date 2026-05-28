#ifndef STREAMING_SET_COVER_H
#define STREAMING_SET_COVER_H

#include <vector>
#include <string>
#include <utility>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <queue>

using namespace std;

// Use 64-bit for massive datasets
using ll = long long;

// Edge = (set_id, element)
using Edge = pair<ll, ll>;

// Read sets from file
vector<vector<ll>> read_sets(const string& filename);

// Greedy Set Cover - Lazy Heap
pair<vector<ll>, vector<vector<ll>>> greedy_set_cover_heap(
    const vector<vector<ll>>& sets
);

// Group alpha consecutive sets into supersets
pair<vector<ll>, vector<vector<ll>>> alpha_grouped_set_cover_dfg(
    const vector<vector<ll>>& sets,
    ll alpha
);

// Edge-arrival streaming version
pair<vector<ll>, vector<vector<ll>>> alpha_grouped_edge_arrival_dfg(
    const vector<Edge>& edge_stream,
    ll alpha
);

tuple<vector<ll>, vector<vector<ll>>, vector<ll>>
prediction_guided_set_cover_with_dfg(
    const vector<vector<ll>>& sets,
    const vector<int>& noisy_predictions,
    ll threshold
);


bool verify_set_cover(
    const vector<vector<ll>>& sets,
    const vector<ll>& picked_indices
);



#endif