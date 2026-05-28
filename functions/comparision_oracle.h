#ifndef PYTHIA_STREAMING_KSET_H
#define PYTHIA_STREAMING_KSET_H

#include <vector>
#include <functional>
#include <cstdint>

using namespace std;

using ll = long long;

/* ---------- Faulty Oracle ---------- */

struct FaultyOracle {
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

    int get_label(ll x) const {
        if (x < 0 || x >= (ll)label->size())
            throw invalid_argument("Label index out of range");

        return (*label)[x];
    }
};

FaultyOracle make_kwise_faulty_oracle(
    ll num_sets,
    const vector<ll>& cluster1,
    double epsilon,
    int independence_k,
    uint64_t seed = 123456789ULL
);
/* ---------- Output Result ---------- */

struct PythiaResult {
    bool success = false;

    vector<ll> chosen_cluster;
    vector<vector<ll>> candidate_k_clusters;

    vector<ll> C1;
    vector<ll> C2;

    ll count1 = 0;
    ll count2 = 0;

    ll A_size = 0;
    ll B_size = 0;

    ll num_components_on_A = 0;
};

/* ---------- Main Algorithm ---------- */

PythiaResult pythia2truth_streaming_kset_cpp(
    const vector<ll>& items,
    const vector<vector<ll>>& sets,
    const function<int(ll,ll)>& oracle,
    double epsilon,
    ll k,
    uint64_t seed = 123456789ULL,
    bool sort_output = true,
    bool verbose = false
);

#endif