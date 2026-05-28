#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "/Users/dienma/Desktop/honours project/functions/comparision_oracle.h"
#include "/Users/dienma/Desktop/honours project/functions/kwise_flip.h"
#include "/Users/dienma/Desktop/honours project/functions/streaming_coverage.h"
#include "/Users/dienma/Desktop/honours project/functions/streaming_set_cover.h"
#include "/Users/dienma/Desktop/honours project/functions/helpers.h"

using namespace std;
using namespace std::chrono;

using ll = long long;


int MV_Vs_Greedy_Algorithms_Compare_with_Shuffling(
    const vector<string> &files,
    ll k = 100,
    double eps = 0.1,
    const string &shuffled_csv =
        "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_shuffled.csv")
{
    ofstream fout_shuffle(shuffled_csv);

    string header =
        "dataset,k,num_sets,run_id,"
        "MV_coverage,greedy_coverage,"
        "MV_indices,greedy_indices\n";

    fout_shuffle << header;

    mt19937 rng(123456);

    for (const string &filename : files)
    {
        try
        {
            vector<vector<ll>> original_sets =
                read_sets(filename);

            string dataset =
                base_name(filename);

            ll n_sets =
                (ll)original_sets.size();

            if (k <= 0 || k > n_sets)
            {
                cerr << "Skipping "
                     << dataset
                     << " because k = "
                     << k
                     << " is invalid for num_sets = "
                     << n_sets
                     << "\n";

                continue;
            }

            ll T =
                compute_shuffle_runs(n_sets);

            cout << "\nDataset: "
                 << dataset
                 << "\n";

            cout << "Total sets: "
                 << n_sets
                 << "\n";

            cout << "max k: "
                 << k
                 << "\n";

            cout << "Shuffle runs: "
                 << T
                 << "\n";

            auto greedy_result =
                greedy_max_k_coverage(
                    original_sets,
                    k);

            vector<ll> greedy_indices =
                greedy_result.first;

            cout << "Greedy computed once."
                 << " | selected sets = "
                 << greedy_indices.size()
                 << "\n";

            for (ll run = 1; run <= T; ++run)
            {
                vector<ll> permutation(n_sets);

                iota(
                    permutation.begin(),
                    permutation.end(),
                    0);

                shuffle(
                    permutation.begin(),
                    permutation.end(),
                    rng);

                vector<vector<ll>> shuffled_sets(n_sets);

                for (ll pos = 0; pos < n_sets; ++pos)
                {
                    shuffled_sets[pos] =
                        original_sets[permutation[pos]];
                }

                for (ll i = 1; i <= k; ++i)
                {
                    auto MV_result =
                        low_space_coverage(
                            shuffled_sets,
                            i,
                            eps);

                    vector<ll> MV_original_indices =
                        map_shuffled_to_original_indices(
                            MV_result.first,
                            permutation);

                    vector<ll> greedy_prefix =
                        prefix_indices(
                            greedy_indices,
                            i);

                    ll MV_cov =
                        coverage_from_indices(
                            original_sets,
                            MV_original_indices);

                    ll greedy_cov =
                        coverage_from_indices(
                            original_sets,
                            greedy_prefix);

                    fout_shuffle
                        << dataset << ","
                        << i << ","
                        << n_sets << ","
                        << run << ","
                        << MV_cov << ","
                        << greedy_cov << ","
                        << "\""
                        << indices_to_string(MV_original_indices)
                        << "\","
                        << "\""
                        << indices_to_string(greedy_prefix)
                        << "\"\n";
                }

                cout << "shuffle run = "
                     << run
                     << " written for k = 1 to "
                     << k
                     << "\n";
            }
        }

        catch (const exception &e)
        {
            cerr << filename
                 << " : "
                 << e.what()
                 << endl;
        }
    }

    fout_shuffle.close();

    cout << "\nSaved shuffled results: "
         << shuffled_csv
         << "\n";

    return 0;
}

int MV_Vs_Greedy_Algorithms_Compare_No_Shuffle(
    const vector<string> &files,
    ll k = 50,
    double eps = 0.1,
    const string &no_shuffle_csv =
        "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv")
{
    ofstream fout_no_shuffle(no_shuffle_csv);

    string header =
        "dataset,k,num_sets,run_id,"
        "MV_coverage,greedy_coverage,"
        "MV_indices,greedy_indices\n";

    fout_no_shuffle << header;

    for (const string &filename : files)
    {
        try
        {
            vector<vector<ll>> original_sets = read_sets(filename);

            string dataset = base_name(filename);
            ll n_sets = (ll)original_sets.size();

            if (k <= 0 || k > n_sets)
            {
                cerr << "Skipping "
                     << dataset
                     << " because k = "
                     << k
                     << " is invalid for num_sets = "
                     << n_sets
                     << "\n";
                continue;
            }

            cout << "\nDataset: " << dataset << "\n";
            cout << "Total sets: " << n_sets << "\n";
            cout << "max k: " << k << "\n";

            auto greedy_result =
                greedy_max_k_coverage(original_sets, k);

            vector<ll> greedy_indices = greedy_result.first;

            cout << "Greedy computed once."
                 << " | selected sets = "
                 << greedy_indices.size()
                 << "\n";

            for (ll i = 1; i <= k; ++i)
            {
                auto MV_result =
                    low_space_coverage(original_sets, i, eps);

                vector<ll> MV_indices = MV_result.first;

                vector<ll> greedy_prefix =
                    prefix_indices(greedy_indices, i);

                ll MV_cov =
                    coverage_from_indices(original_sets, MV_indices);

                ll greedy_cov =
                    coverage_from_indices(original_sets, greedy_prefix);

                fout_no_shuffle
                    << dataset << ","
                    << i << ","
                    << n_sets << ","
                    << 0 << ","
                    << MV_cov << ","
                    << greedy_cov << ","
                    << "\""
                    << indices_to_string(MV_indices)
                    << "\","
                    << "\""
                    << indices_to_string(greedy_prefix)
                    << "\"\n";
            }

            cout << "No-shuffle rows written for k = 1 to "
                 << k
                 << "\n";
        }

        catch (const exception &e)
        {
            cerr << filename << " : " << e.what() << endl;
        }
    }

    fout_no_shuffle.close();

    cout << "\nSaved no-shuffle results: "
         << no_shuffle_csv
         << "\n";

    return 0;
}

int Extract_LAA_From_MV_Greedy_CSV(
    const vector<string> &dataset_files,
    const vector<ll> &k_values,
    const vector<double> &oracle_epsilons,
    const vector<double> &laa_epsilons,
    int t,
    const string &data_folder = "Data",
    const string &input_csv =
        "Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv",
    const string &output_csv =
        "test")
{
    ifstream fin(input_csv);
    ofstream fout(output_csv);

    if (!fin.is_open())
        throw runtime_error("Cannot open input CSV");

    if (!fout.is_open())
        throw runtime_error("Cannot open output CSV");

    if (t <= 0)
        throw runtime_error("t must be positive");

    unordered_set<ll> allowed_k(k_values.begin(), k_values.end());

    unordered_map<string, vector<vector<ll>>> dataset_cache;

    for (const string &file : dataset_files)
    {
        string full_path = file;
        dataset_cache[file] = read_sets(full_path);
        dataset_cache[base_name(file)] = dataset_cache[file];
    }

    string header;
    getline(fin, header);

    fout
        << header
        << ",oracle_epsilon,LAA_epsilon,run_id,oracle_seed,"
        << "robust_coverage,pythia_coverage,LAA_coverage,LAA_source,"
        << "robust_indices,pythia_indices,LAA_indices\n";

    string line;

    uint64_t experiment_seed = 1;
    const uint64_t pythia_seed_base = 987654321ULL;

    while (getline(fin, line))
    {
        if (line.empty())
            continue;

        vector<string> f = split_csv_line(line);

        if (f.size() < 8)
        {
            cerr << "Skipping malformed row: " << line << "\n";
            continue;
        }

        string dataset = f[0];
        ll k = stoll(f[1]);

        if (!allowed_k.count(k))
        {
            continue;
        }

        ll MV_cov = stoll(f[4]);

        vector<ll> MV_indices = parse_indices(f[6]);
        vector<ll> greedy_indices = parse_indices(f[7]);

        if (!dataset_cache.count(dataset))
        {
            cerr << "Dataset not found in dataset_files: "
                 << dataset << "\n";
            continue;
        }

        const vector<vector<ll>> &sets = dataset_cache[dataset];
        ll num_sets = (ll)sets.size();

        vector<ll> items(num_sets);
        for (ll i = 0; i < num_sets; ++i)
        {
            items[i] = i;
        }

        int independence_level =
            2 * (int)ceil(log(20.0 * (double)num_sets));

        ll robust_cov = MV_cov;
        vector<ll> robust_indices = MV_indices;

        for (int run_id = 1; run_id <= t; ++run_id)
        {
            for (double oracle_epsilon : oracle_epsilons)
            {
                for (double laa_epsilon : laa_epsilons)
                {

                    uint64_t oracle_seed = experiment_seed++;
                    uint64_t pythia_seed = pythia_seed_base + oracle_seed;

                    FaultyOracle faulty = make_kwise_faulty_oracle(
                        num_sets,
                        greedy_indices,
                        oracle_epsilon,
                        independence_level,
                        oracle_seed);

                    PythiaResult pythia_result =
                        pythia2truth_streaming_kset_cpp(
                            items,
                            sets,
                            faulty.oracle,
                            laa_epsilon,
                            k,
                            pythia_seed,
                            true,
                            false);

                    vector<ll> pythia_indices =
                        pythia_result.success
                            ? pythia_result.chosen_cluster
                            : vector<ll>{};

                    ll pythia_cov =
                        coverage_from_indices(sets, pythia_indices);

                    ll LAA_cov;
                    string LAA_source;
                    vector<ll> LAA_indices;

                    if (robust_cov >= pythia_cov)
                    {
                        LAA_cov = robust_cov;
                        LAA_source = "Robust";
                        LAA_indices = robust_indices;
                    }
                    else
                    {
                        LAA_cov = pythia_cov;
                        LAA_source = "Pythia";
                        LAA_indices = pythia_indices;
                    }

                    fout
                        << line << ","
                        << oracle_epsilon << ","
                        << laa_epsilon << ","
                        << run_id << ","
                        << oracle_seed << ","
                        << robust_cov << ","
                        << pythia_cov << ","
                        << LAA_cov << ","
                        << LAA_source << ","
                        << "\"" << indices_to_string(robust_indices) << "\","
                        << "\"" << indices_to_string(pythia_indices) << "\","
                        << "\"" << indices_to_string(LAA_indices) << "\"\n";
                }
            }
        }
    }

    return 0;
}

int main()
{
    vector<string> files = {
        "Data/Real_Data/pumsb.dat"
    };

    vector<ll> k_values = {
        5
    };

    vector<double> oracle_epsilons = {
        // 0.05,
        // 0.10,
        0.15,
        0.20,
        0.25
    };

    vector<double> laa_epsilons = {
        // 0.20,
        // 0.21,
        // 0.22,
        // 0.23,
        // 0.24,
        // 0.25,
        // 0.26,
        0.27,
        0.28,
        0.29
    };

    Extract_LAA_From_MV_Greedy_CSV(
        files,
        k_values,
        oracle_epsilons,
        laa_epsilons,
        10,
        "Data/Real_Data",
        "test/no_shuffle.csv",
        "test/laa_from_mv_greedy.csv"
    );

    return 0;
}