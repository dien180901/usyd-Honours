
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
#include <unordered_set>
#include <functional>
#include <stdexcept>
#include <iostream>
using namespace std;

using ll = long long;

using namespace std;

using ll = long long;



struct KWiseFaultyOracle {
    function<int(ll,ll)> oracle;
    shared_ptr<vector<int>> label;

    void set_label(ll x, int value) {
        if (x < 0 || x >= (ll)label->size())
            throw invalid_argument("Label index out of range");

        if (value != 1 && value != -1)
            throw invalid_argument("Label must be +1 or -1");

        (*label)[x] = value;
    }

    void move_to_cluster1(ll x) {
        set_label(x, +1);
    }

    void move_to_cluster2(ll x) {
        set_label(x, -1);
    }
};
static const uint64_t P = 2305843009213693951ULL; // 2^61 - 1 prime

uint64_t mod_add(uint64_t a, uint64_t b) {
    uint64_t c = a + b;
    if (c >= P || c < a) c -= P;
    return c;
}

uint64_t mod_mul(uint64_t a, uint64_t b) {
    __uint128_t z = (__uint128_t)a * b;
    z = (z >> 61) + (z & P);
    if (z >= P) z -= P;
    return (uint64_t)z;
}

uint64_t eval_poly(const vector<uint64_t>& coeffs, uint64_t x) {
    uint64_t y = 0;
    for (int i = (int)coeffs.size() - 1; i >= 0; --i) {
        y = mod_add(mod_mul(y, x), coeffs[i]);
    }
    return y;
}

uint64_t pair_id(ll u, ll v) {
    uint64_t a = (uint64_t)min(u, v);
    uint64_t b = (uint64_t)max(u, v);

    uint64_t x = a + 0x9e3779b97f4a7c15ULL;
    x ^= b + 0xbf58476d1ce4e5b9ULL + (x << 6) + (x >> 2);

    x %= P;
    if (x == 0) x = 1;
    return x;
}

KWiseFaultyOracle make_kwise_faulty_oracle(
    ll num_sets,
    const vector<ll>& cluster1,
    double epsilon,
    int independence_k,
    uint64_t seed = 123456789ULL
) {
    auto label = make_shared<vector<int>>(num_sets, -1);

    for (ll x : cluster1) {
        if (x < 0 || x >= num_sets)
            throw invalid_argument("Invalid cluster1 index");

        (*label)[x] = +1;
    }

    mt19937_64 rng(seed);

    vector<uint64_t> coeffs(independence_k);
    for (int i = 0; i < independence_k; ++i) {
        coeffs[i] = rng() % P;
    }

    const long double p_correct = 0.5L + epsilon;
    const uint64_t threshold =
        (uint64_t)(p_correct * (long double)P);

    function<int(ll,ll)> oracle =
        [label, coeffs, threshold](ll u, ll v) -> int {
            if (u < 0 || v < 0 ||
                u >= (ll)label->size() ||
                v >= (ll)label->size())
                throw invalid_argument("Oracle query index out of range");

            int true_answer =
                ((*label)[u] == (*label)[v]) ? +1 : -1;

            uint64_t x = pair_id(u, v);
            uint64_t r = eval_poly(coeffs, x);

            bool correct = (r < threshold);

            return correct ? true_answer : -true_answer;
        };

    return {oracle, label};
}
struct PythiaResult {
    bool success = false;
    vector<ll> chosen_cluster;
    vector<vector<ll>> candidate_k_clusters;
    vector<ll> C1, C2;
    ll count1 = 0, count2 = 0;
    ll A_size = 0, B_size = 0;
    ll num_components_on_A = 0;
};

struct FastRNG {
    uint64_t x;
    FastRNG(uint64_t seed = 123456789ULL) : x(seed ? seed : 123456789ULL) {}

    uint64_t next() {
        x ^= x << 7;
        x ^= x >> 9;
        return x;
    }

    ll randint(ll lo, ll hi) {
        return lo + (ll)(next() % (uint64_t)(hi - lo + 1));
    }
};

static void shuffle_vec(vector<ll>& a, FastRNG& rng) {
    for (ll i = (ll)a.size() - 1; i > 0; --i) {
        ll j = rng.randint(0, i);
        swap(a[i], a[j]);
    }
}

vector<vector<ll>> connected_components(const vector<vector<ll>>& adj) {
    ll n = (ll)adj.size();
    vector<char> seen(n, false);
    vector<vector<ll>> comps;

    for (ll s = 0; s < n; ++s) {
        if (seen[s]) continue;

        vector<ll> st;
        st.push_back(s);
        seen[s] = true;

        vector<ll> comp;

        while (!st.empty()) {
            ll u = st.back();
            st.pop_back();
            comp.push_back(u);

            for (ll v : adj[u]) {
                if (!seen[v]) {
                    seen[v] = true;
                    st.push_back(v);
                }
            }
        }

        comps.push_back(move(comp));
    }

    return comps;
}

bool is_clique(const vector<ll>& comp, const vector<vector<ll>>& adj) {
    unordered_set<ll> comp_set;
    comp_set.reserve(comp.size() * 2 + 1);

    for (ll x : comp) comp_set.insert(x);

    ll target_deg = (ll)comp.size() - 1;

    for (ll u : comp) {
        ll deg_inside = 0;

        for (ll v : adj[u]) {
            if (comp_set.count(v)) ++deg_inside;
        }

        if (deg_inside != target_deg) return false;
    }

    return true;
}

bool majority_same_cluster(
    ll u,
    const vector<ll>& cluster,
    const function<int(ll,ll)>& oracle
) {
    if (cluster.empty()) return false;

    ll pos = 0;
    ll neg = 0;
    ll need = (ll)cluster.size() / 2 + 1;

    for (ll c : cluster) {
        int ans = oracle(u, c);

        if (ans == 1) {
            ++pos;
            if (pos >= need) return true;
        } else if (ans == -1) {
            ++neg;
            if (neg >= need) return false;
        } else {
            throw invalid_argument("oracle must return only +1 or -1");
        }
    }

    return pos > neg;
}
ll coverage_size_from_indices(
    const vector<ll>& cluster,
    const vector<vector<ll>>& sets
) {
    unordered_set<ll> covered;

    for (ll idx : cluster) {
        if (idx < 0 || idx >= (ll)sets.size()) continue;

        for (ll x : sets[idx]) {
            covered.insert(x);
        }
    }

    return (ll)covered.size();
}

PythiaResult pythia2truth_streaming_kset_cpp(
    const vector<ll>& items,
    const vector<vector<ll>>& sets,
    const function<int(ll,ll)>& oracle,
    double epsilon,
    ll k,
    uint64_t seed = 123456789ULL,
    bool sort_output = true,
    bool verbose = false
){
    PythiaResult out;

    if (!(epsilon > 0.0 && epsilon <= 0.5))
        throw invalid_argument("epsilon must satisfy 0 < epsilon <= 0.5");

    if (k <= 0)
        throw invalid_argument("k must be positive");

    const vector<ll>& V = items;
    ll m = (ll)V.size();

    if (m < 2) return out;

    ll A_size = 2LL * (ll)ceil(log((double)(20.0 * m)) / (epsilon * epsilon));

    ll B_size = 2LL * (ll)ceil(
        (exp(1.0) * log((double)(100.0 * m))) /
        (4.0 * pow(epsilon, 4.0))
    );

    out.A_size = A_size;
    out.B_size = B_size;

    if (verbose) {
        cerr << "A_size=" << A_size
             << ", B_size=" << B_size
             << ", A+B=" << A_size + B_size
             << ", m=" << m << "\n";
    }

    if (A_size + B_size > m) return out;
    if (B_size == 0) return out;

    vector<ll> prefix;
    prefix.reserve(A_size + B_size);

    for (ll i = 0; i < A_size + B_size; ++i)
        prefix.push_back(V[i]);

    FastRNG rng(seed);
    shuffle_vec(prefix, rng);

    vector<ll> A_items(prefix.begin(), prefix.begin() + A_size);
    vector<ll> B_items(prefix.begin() + A_size, prefix.end());

    // Compact M: M[i * B_size + j] in {-1,+1}
    vector<int8_t> M((size_t)A_size * (size_t)B_size);

    for (ll i = 0; i < A_size; ++i) {
        ll a = A_items[i];

        for (ll j = 0; j < B_size; ++j) {
            int ans = oracle(a, B_items[j]);

            if (ans != 1 && ans != -1)
                throw invalid_argument("oracle must return only +1 or -1");

            M[(size_t)i * B_size + j] = (int8_t)ans;
        }
    }

    // Build positive graph directly: edge i-j iff dot(M[i], M[j]) >= 0
    vector<vector<ll>> pos_graph(A_size);

    for (ll i = 0; i < A_size; ++i) {
        const int8_t* row_i = &M[(size_t)i * B_size];

        for (ll j = i + 1; j < A_size; ++j) {
            const int8_t* row_j = &M[(size_t)j * B_size];

            ll dot = 0;

            for (ll b = 0; b < B_size; ++b) {
                dot += (ll)row_i[b] * (ll)row_j[b];
            }

            if (dot >= 0) {
                pos_graph[i].push_back(j);
                pos_graph[j].push_back(i);
            }
        }
    }

    vector<vector<ll>> comps = connected_components(pos_graph);
    out.num_components_on_A = (ll)comps.size();

    if (verbose) {
        cerr << "num_components_on_A=" << comps.size() << "\n";
    }

    if ((ll)comps.size() > 2) return out;

    for (const auto& comp : comps) {
        if (!is_clique(comp, pos_graph)) return out;
    }

    unordered_set<ll> C1_set, C2_set;
    C1_set.reserve((size_t)k * 2 + 10);
    C2_set.reserve((size_t)k * 2 + 10);

    if ((ll)comps.size() == 2) {
        if (comps[1].size() > comps[0].size())
            swap(comps[0], comps[1]);

        vector<ll> large_seed_list;
        large_seed_list.reserve(comps[0].size());

        for (ll idx : comps[0]) {
            ll x = A_items[idx];
            large_seed_list.push_back(x);
            if ((ll)C1_set.size() < k) C1_set.insert(x);
        }

        for (ll idx : comps[1]) {
            ll x = A_items[idx];
            if ((ll)C2_set.size() < k) C2_set.insert(x);
        }

  
        for (ll i = 0; i < A_size + B_size; ++i) {
            ll u = V[i];

            if (majority_same_cluster(u, large_seed_list, oracle)) {
                if ((ll)C1_set.size() < k) C1_set.insert(u);
            } else {
                if ((ll)C2_set.size() < k) C2_set.insert(u);
            }
        }

        for (ll i = A_size + B_size; i < m; ++i) {
            ll u = V[i];

            if (majority_same_cluster(u, large_seed_list, oracle)) {
                if ((ll)C1_set.size() < k) C1_set.insert(u);
            } else {
                if ((ll)C2_set.size() < k) C2_set.insert(u);
            }
        }

    } else if ((ll)comps.size() == 1) {
        vector<ll> seed_list;
        seed_list.reserve(comps[0].size());

        unordered_set<ll> seed_set;
        seed_set.reserve(comps[0].size() * 2 + 1);

        for (ll idx : comps[0]) {
            ll x = A_items[idx];
            seed_list.push_back(x);
            seed_set.insert(x);
            if ((ll)C1_set.size() < k) C1_set.insert(x);
        }

        unordered_set<ll> prefix_unique;
        prefix_unique.reserve((A_size + B_size) * 2 + 1);

        for (ll x : A_items) prefix_unique.insert(x);
        for (ll x : B_items) prefix_unique.insert(x);

        for (ll u : prefix_unique) {
            if (seed_set.count(u)) continue;

            if (majority_same_cluster(u, seed_list, oracle)) {
                if ((ll)C1_set.size() < k) C1_set.insert(u);
            } else {
                if ((ll)C2_set.size() < k) C2_set.insert(u);
            }
        }

        for (ll i = A_size + B_size; i < m; ++i) {
            ll u = V[i];

            if (majority_same_cluster(u, seed_list, oracle)) {
                if ((ll)C1_set.size() < k) C1_set.insert(u);
            } else {
                if ((ll)C2_set.size() < k) C2_set.insert(u);
            }
        }

    } else {
        return out;
    }

    out.C1.assign(C1_set.begin(), C1_set.end());
    out.C2.assign(C2_set.begin(), C2_set.end());

    out.count1 = (ll)out.C1.size();
    out.count2 = (ll)out.C2.size();

    if (sort_output) {
        sort(out.C1.begin(), out.C1.end());
        sort(out.C2.begin(), out.C2.end());
    }

    bool C1_is_k = ((ll)out.C1.size() == k);
    bool C2_is_k = ((ll)out.C2.size() == k);

    if (C1_is_k) out.candidate_k_clusters.push_back(out.C1);
    if (C2_is_k) out.candidate_k_clusters.push_back(out.C2);

    ll cov1 = coverage_size_from_indices(out.C1, sets);
    ll cov2 = coverage_size_from_indices(out.C2, sets);

    if (C1_is_k && !C2_is_k) {
        out.chosen_cluster = out.C1;
    } else if (!C1_is_k && C2_is_k) {
        out.chosen_cluster = out.C2;
    } else if (C1_is_k && C2_is_k) {
        out.chosen_cluster = (cov1 >= cov2) ? out.C1 : out.C2;
    } else {
        out.chosen_cluster = (cov1 >= cov2) ? out.C1 : out.C2;
    }

    out.success = true;
    return out;
}