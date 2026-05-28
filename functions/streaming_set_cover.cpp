#include "streaming_set_cover.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <sstream>

using namespace std;



// =============================
// Greedy Set Cover - Lazy Heap
// =============================
pair<vector<ll>, vector<vector<ll>>> greedy_set_cover_heap(
    const vector<vector<ll>>& sets
) {
    ll m = (ll)sets.size();

    unordered_set<ll> universe, covered;

    for (const auto& s : sets) {
        for (ll x : s) universe.insert(x);
    }

    ll n = (ll)universe.size();

    if (n == 0) {
        return {{}, {}};
    }

    vector<ll> picked_indices;
    vector<vector<ll>> picked_sets;
    vector<char> picked(m, false);

    unordered_map<ll, ll> seen;
    ll stamp = 1;

    auto gain_of = [&](ll i) {
        ll gain = 0;
        ++stamp;

        for (ll x : sets[i]) {
            if (covered.count(x)) continue;

            if (seen[x] != stamp) {
                seen[x] = stamp;
                ++gain;
            }
        }

        return gain;
    };

    auto take = [&](ll i) {
        picked[i] = true;
        picked_indices.push_back(i);
        picked_sets.push_back(sets[i]);

        for (ll x : sets[i]) {
            covered.insert(x);
        }
    };

    // max heap: {gain, set_index}
    priority_queue<pair<ll, ll>> pq;

    for (ll i = 0; i < m; ++i) {
        ll gain = gain_of(i);
        if (gain > 0) {
            pq.push({gain, i});
        }
    }

    while (!pq.empty() && (ll)covered.size() < n) {
        auto [old_gain, i] = pq.top();
        pq.pop();

        if (picked[i]) continue;

        ll real_gain = gain_of(i);

        if (real_gain == 0) continue;

        // Lazy check:
        // If the recomputed gain is still at least as good as the next best
        // heap estimate, then this set is safe to pick.
        if (pq.empty() || real_gain >= pq.top().first) {
            take(i);
        } else {
            pq.push({real_gain, i});
        }
    }

    return {picked_indices, picked_sets};
}
// =============================
// Alpha Grouped Set Cover
// =============================
pair<vector<ll>, vector<vector<ll>>> alpha_grouped_set_cover_dfg(
    const vector<vector<ll>>& sets,
    ll alpha
) {
    if (alpha <= 0) {
        throw invalid_argument("alpha must be positive");
    }

    ll n = (ll)sets.size();

    vector<vector<ll>> groups;
    vector<vector<ll>> merged_sets;

    for (ll start = 0; start < n; start += alpha) {
        ll end = min(start + alpha, n);

        vector<ll> ids;
        unordered_set<ll> merged;

        for (ll i = start; i < end; ++i) {
            ids.push_back(i);

            for (ll x : sets[i])
                merged.insert(x);
        }

        vector<ll> temp(merged.begin(), merged.end());

        groups.push_back(std::move(ids));
        merged_sets.push_back(std::move(temp));
    }

    auto ans = greedy_set_cover_heap(merged_sets);

    vector<ll> picked_indices;
    vector<vector<ll>> picked_sets;

    for (ll g : ans.first) {
        for (ll idx : groups[g]) {
            picked_indices.push_back(idx);
            picked_sets.push_back(sets[idx]);
        }
    }

    return {picked_indices, picked_sets};
}

// =============================
// Alpha Grouped Edge Arrival
// =============================
pair<vector<ll>, vector<vector<ll>>> alpha_grouped_edge_arrival_dfg(
    const vector<Edge>& edge_stream,
    ll alpha
) {
    if (alpha <= 0) {
        throw invalid_argument("alpha must be positive");
    }

    vector<vector<ll>> groups;
    vector<unordered_set<ll>> merged_hash;

    unordered_map<ll,ll> set_to_group;
    unordered_map<ll, vector<ll>> set_elements;

    groups.emplace_back();
    merged_hash.emplace_back();

    for (auto [set_id, element] : edge_stream) {
        if (!set_to_group.count(set_id)) {
            if ((ll)groups.back().size() == alpha) {
                groups.emplace_back();
                merged_hash.emplace_back();
            }

            ll g = (ll)groups.size() - 1;
            set_to_group[set_id] = g;
            groups[g].push_back(set_id);
        }

        ll g = set_to_group[set_id];

        set_elements[set_id].push_back(element);
        merged_hash[g].insert(element);
    }

    vector<vector<ll>> merged_sets;
    for (auto& h : merged_hash) {
        merged_sets.emplace_back(h.begin(), h.end());
    }

    auto ans = greedy_set_cover_heap(merged_sets);

    vector<ll> picked_indices;
    vector<vector<ll>> picked_sets;

    for (ll g : ans.first) {
        for (ll id : groups[g]) {
            picked_indices.push_back(id);
            picked_sets.push_back(std::move(set_elements[id]));
        }
    }

    return {picked_indices, picked_sets};
}

tuple<vector<ll>, vector<vector<ll>>, vector<ll>>
prediction_guided_set_cover_with_dfg(
    const vector<vector<ll>>& sets,
    const vector<int>& noisy_predictions,
    ll threshold
) {
   

    vector<ll> chosen_indices;
    vector<vector<ll>> chosen_parts;

    unordered_set<ll> covered;
    unordered_set<ll> universe;

    for (const auto& S : sets) {
        for (ll x : S) {
            universe.insert(x);
        }
    }

    // First pass: prediction-guided large sets
    for (ll idx = 0; idx < (ll)sets.size(); ++idx) {
        const auto& S = sets[idx];

        if ((ll)S.size() < threshold) continue;

        ll yes_count = 0;
        vector<ll> gain_part;
        gain_part.reserve(S.size());

        for (ll x : S) {
            if (x >= 0 && x < (ll)noisy_predictions.size()) {
                yes_count += noisy_predictions[(size_t)x];
            }

            if (!covered.count(x)) {
                gain_part.push_back(x);
            }
        }

        if (!gain_part.empty() && yes_count > (ll)S.size() / 2.0) {
            chosen_indices.push_back(idx);
            chosen_parts.push_back(std::move(gain_part));

            for (ll x : chosen_parts.back()) {
                covered.insert(x);
            }
        }
    }

    if (covered.size() == universe.size()) {
        return {
            chosen_indices,
            chosen_parts,
            vector<ll>(covered.begin(), covered.end())
        };
    }

    // Build residual instance
    vector<vector<ll>> residual_sets;
    vector<ll> residual_to_original;

    residual_sets.reserve(sets.size());
    residual_to_original.reserve(sets.size());

    for (ll idx = 0; idx < (ll)sets.size(); ++idx) {
        const auto& S = sets[(size_t)idx];
    
        // Residual fallback only considers sets smaller than threshold
        if ((ll)S.size() >= threshold) continue;
    
        vector<ll> residual;
    
        for (ll x : S) {
            if (!covered.count(x)) {
                residual.push_back(x);
            }
        }
    
        if (!residual.empty()) {
            residual_to_original.push_back(idx);
            residual_sets.push_back(std::move(residual));
        }
    }

    // DFG fallback
    auto dfg_result = greedy_set_cover_heap(residual_sets);

    for (ll residual_idx : dfg_result.first) {
        ll original_idx = residual_to_original[(size_t)residual_idx];

        vector<ll> new_part;

        for (ll x : sets[(size_t)original_idx]) {
            if (!covered.count(x)) {
                new_part.push_back(x);
            }
        }

        if (!new_part.empty()) {
            chosen_indices.push_back(original_idx);
            chosen_parts.push_back(std::move(new_part));

            for (ll x : chosen_parts.back()) {
                covered.insert(x);
            }
        }

        if (covered.size() == universe.size()) break;
    }

    return {
        chosen_indices,
        chosen_parts,
        vector<ll>(covered.begin(), covered.end())
    };
}

bool verify_set_cover(
    const vector<vector<ll>>& sets,
    const vector<ll>& picked_indices
)
{
    unordered_set<ll> universe;
    unordered_set<ll> covered;

    for (const auto& S : sets)
        for (ll x : S)
            universe.insert(x);

    for (ll idx : picked_indices) {
        if (idx < 0 || idx >= (ll)sets.size())
            return false;

        for (ll x : sets[idx])
            covered.insert(x);
    }

    return covered.size() == universe.size();
}


