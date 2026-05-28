#ifndef HELPERS_H
#define HELPERS_H

#include <string>
#include <vector>

using ll = long long;

std::vector<std::vector<ll>> read_sets(const std::string& filename);

std::string base_name(const std::string& path);

std::vector<std::string> split_csv_line(const std::string& line);

ll coverage_of_solution(const std::vector<std::vector<ll>>& picked_sets);

std::string indices_to_string(const std::vector<ll>& idx);

std::vector<ll> prefix_indices(const std::vector<ll>& indices, ll len);

ll coverage_from_indices(
    const std::vector<std::vector<ll>>& sets,
    const std::vector<ll>& indices
);

std::vector<ll> map_shuffled_to_original_indices(
    const std::vector<ll>& shuffled_indices,
    const std::vector<ll>& permutation
);

ll compute_shuffle_runs(ll m);

std::vector<ll> parse_indices(const std::string& s);
std::pair<ll, ll> get_instance_size(
    const std::vector<std::vector<ll>>& sets
);

void save_solution_to_file(
    const std::string& filename,
    const std::vector<std::vector<ll>>& sets,
    const std::vector<ll>& picked_indices
);
#endif