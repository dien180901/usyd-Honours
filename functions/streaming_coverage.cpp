
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <ctime>
#include <random>
#include <vector>
#include <unordered_map>
#include <set>
#include <utility>
#include <algorithm>
// #include <omp.h>
#include <cstdlib>
#include <memory>





using namespace std;

using ll = long long;


pair<vector<ll>, vector<vector<ll>>> greedy_max_k_coverage(
    const vector<vector<ll>>& sets,
    ll k_select
) {
    if (k_select <= 0) return {{}, {}};

    ll m = (ll)sets.size();

    unordered_set<ll> covered;
    vector<char> picked(m, false);

    vector<ll> picked_indices;
    vector<vector<ll>> picked_sets;

    unordered_map<ll, ll> seen;
    ll stamp = 1;

    auto gain_of = [&](ll i) -> ll {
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

    for (ll step = 0; step < k_select; ++step) {
        ll best_i = -1;
        ll best_gain = 0;
    
        for (ll i = 0; i < m; ++i) {
            if (picked[i]) continue;
    
            ll gain = gain_of(i);
    
            if (gain > best_gain) {
                best_gain = gain;
                best_i = i;
            }
        }
    
        if (best_i == -1 || best_gain == 0) {
            for (ll i = 0; i < m && (ll)picked_indices.size() < k_select; ++i) {
                if (!picked[i]) {
                    take(i);
                }
            }
            break;
        }
    
        take(best_i);
    }

    return {picked_indices, picked_sets};
}

using namespace std;

using ll = long long;


pair<vector<ll>, vector<vector<ll>>> threshold_streaming_max_k_coverage_no_post(
    const vector<vector<ll>>& sets,
    ll k_select,
    double z
) {
    if (k_select <= 0) return {{}, {}};
    if (z <= 0.0) throw invalid_argument("z must be > 0");

    unordered_set<ll> covered;
    vector<ll> picked_indices;
    vector<vector<ll>> picked_sets;

    ll m = (ll)sets.size();
    double threshold = z / (double)k_select;

    unordered_map<ll,ll> seen;
    ll stamp = 1;

    auto gain_of = [&](ll i) -> ll {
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
        // This preserves streaming pick order
        picked_indices.push_back(i);
        picked_sets.push_back(sets[i]);

        for (ll x : sets[i]) {
            covered.insert(x);
        }
    };

    for (ll i = 0; i < m; ++i) {
        if ((ll)picked_indices.size() >= k_select) break;

        ll gain = gain_of(i);

        if ((double)gain >= threshold) {
            take(i);
        }
    }

    return {picked_indices, picked_sets};
}

pair<vector<ll>, vector<vector<ll>>> threshold_guessing_max_k_coverage_no_post(
    const vector<vector<ll>>& sets,
    ll k_select
) {
    if (k_select <= 0) return {{}, {}};

    unordered_set<ll> universe;
    for (const auto& S : sets)
        for (ll x : S)
            universe.insert(x);

    ll U = (ll)universe.size();
    if (U == 0) return {{}, {}};

    vector<ll> best_indices;
    vector<vector<ll>> best_sets;
    ll best_cov = -1;

    for (double z = 1.0; z <= 2.0 * U; z *= 2.0) {
        auto result =
            threshold_streaming_max_k_coverage_no_post(
                sets,
                k_select,
                z
            );

        unordered_set<ll> covered;
        for (const auto& S : result.second)
            for (ll x : S)
                covered.insert(x);

        ll cov = (ll)covered.size();

        if (cov > best_cov) {
            best_cov = cov;

          
            best_indices = result.first;
            best_sets = result.second;
        }
    }

    return {best_indices, best_sets};
}

pair<vector<ll>, vector<vector<ll>>> low_space_coverage(
    const vector<vector<ll>>& sets,
    ll k_select,
    double eps = 0.1
) {
    if (k_select <= 0) return {{}, {}};

    if (eps <= 0.0 || eps >= 1.0) {
        throw invalid_argument("eps must be in (0, 1)");
    }

    unordered_set<ll> universe;
    for (const auto& S : sets) {
        for (ll x : S) universe.insert(x);
    }

    ll U = (ll)universe.size();
    if (U == 0) return {{}, {}};

    vector<double> guesses;

    for (double z = 1.0; z <= (1.0 + eps) * U; z *= (1.0 + eps)) {
        guesses.push_back(z);
    }

    vector<ll> global_best_indices;
    vector<vector<ll>> global_best_sets;
    ll global_best_cov = -1;

    #pragma omp parallel
    {
        vector<ll> local_best_indices;
        vector<vector<ll>> local_best_sets;
        ll local_best_cov = -1;

        #pragma omp for schedule(dynamic)
        for (ll t = 0; t < (ll)guesses.size(); ++t) {
            double z = guesses[t];

            auto result =
                threshold_streaming_max_k_coverage_no_post(
                    sets,
                    k_select,
                    z / 2.0
                );

            unordered_set<ll> covered;
            ll cov = 0;

            for (const auto& S : result.second) {
                for (ll x : S) {
                    if (covered.insert(x).second) {
                        cov++;
                    }
                }
            }

            if (cov > local_best_cov) {
                local_best_cov = cov;
                local_best_indices = result.first;
                local_best_sets = result.second;
            }
        }

        #pragma omp critical
        {
            if (local_best_cov > global_best_cov) {
                global_best_cov = local_best_cov;
                global_best_indices = local_best_indices;
                global_best_sets = local_best_sets;
            }
        }
    }

    return {global_best_indices, global_best_sets};
}