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
using namespace std;
using namespace std::chrono;

using ll = long long;
vector<vector<ll>> read_sets(const string &filename)
{
    vector<vector<ll>> S;

    ifstream file(filename);
    if (!file.is_open())
    {
        throw runtime_error("Could not open file: " + filename);
    }

    string line;
    line.reserve(4096);

    while (getline(file, line))
    {
        if (line.empty())
            continue;

        vector<ll> Si;
        Si.reserve(32);

        ll num = 0;
        bool in_num = false;

        for (char c : line)
        {
            if (c >= '0' && c <= '9')
            {
                num = num * 10 + (c - '0');
                in_num = true;
            }
            else
            {
                if (in_num)
                {
                    Si.push_back(num);
                    num = 0;
                    in_num = false;
                }
            }
        }

        if (in_num)
        {
            Si.push_back(num);
        }

        if (!Si.empty())
        {
            S.push_back(std::move(Si));
        }
    }

    return S;
}

string base_name(const string &path)
{
    size_t pos = path.find_last_of("/\\");
    string name = (pos == string::npos) ? path : path.substr(pos + 1);

    size_t dot = name.find_last_of('.');
    if (dot != string::npos)
    {
        name = name.substr(0, dot);
    }

    return name;
}

ll coverage_of_solution(const vector<vector<ll>> &picked_sets)
{
    unordered_set<ll> covered;

    for (const auto &s : picked_sets)
    {
        for (ll x : s)
        {
            covered.insert(x);
        }
    }

    return (ll)covered.size();
}

string indices_to_string(const vector<ll> &idx)
{
    stringstream ss;
    ss << "[";

    for (size_t i = 0; i < idx.size(); ++i)
    {
        ss << idx[i];

        if (i + 1 < idx.size())
        {
            ss << ",";
        }
    }

    ss << "]";
    return ss.str();
}

vector<ll> prefix_indices(const vector<ll> &indices, ll len)
{
    vector<ll> out;

    for (ll i = 0; i < len && i < (ll)indices.size(); ++i)
    {
        out.push_back(indices[i]);
    }

    return out;
}

ll coverage_from_indices(
    const vector<vector<ll>> &sets,
    const vector<ll> &indices)
{
    unordered_set<ll> covered;

    for (ll idx : indices)
    {
        if (idx >= 0 && idx < (ll)sets.size())
        {
            for (ll x : sets[(size_t)idx])
            {
                covered.insert(x);
            }
        }
    }

    return (ll)covered.size();
}

vector<ll> map_shuffled_to_original_indices(
    const vector<ll> &shuffled_indices,
    const vector<ll> &permutation)
{
    vector<ll> original_indices;

    for (ll idx : shuffled_indices)
    {
        if (idx >= 0 && idx < (ll)permutation.size())
        {
            original_indices.push_back(permutation[(size_t)idx]);
        }
    }

    return original_indices;
}

ll compute_shuffle_runs(ll m)
{
    ll T = 1000;

    while (m >= 10000)
    {
        T /= 10;
        m /= 10;

        if (T <= 1)
        {
            return 1;
        }
    }

    return T;
}

vector<ll> parse_indices(const string &s)
{
    vector<ll> out;
    string num;

    for (char c : s)
    {
        if (isdigit((unsigned char)c) || c == '-')
        {
            num.push_back(c);
        }
        else
        {
            if (!num.empty())
            {
                out.push_back(stoll(num));
                num.clear();
            }
        }
    }

    if (!num.empty())
    {
        out.push_back(stoll(num));
    }

    return out;
}

vector<string> split_csv_line(const string &line)
{
    vector<string> fields;
    string cur;
    bool in_quotes = false;

    for (char c : line)
    {
        if (c == '"')
        {
            in_quotes = !in_quotes;
        }
        else if (c == ',' && !in_quotes)
        {
            fields.push_back(cur);
            cur.clear();
        }
        else
        {
            cur.push_back(c);
        }
    }

    fields.push_back(cur);
    return fields;
}

pair<ll, ll> get_instance_size(const vector<vector<ll>> &sets)
{
    unordered_set<ll> universe;

    for (const auto &S : sets)
    {
        for (ll x : S)
        {
            universe.insert(x);
        }
    }

    ll n = (ll)universe.size();
    ll m = (ll)sets.size();

    return {n, m};
}

void save_solution_to_file(
    const string &filename,
    const vector<vector<ll>> &sets,
    const vector<ll> &picked_indices)
{
    ofstream out(filename);

    if (!out.is_open())
    {
        throw runtime_error("Could not open output file: " + filename);
    }

    out << "picked_indices\n";

    for (ll idx : picked_indices)
    {
        out << idx << "\n";
    }

    out << "\n";

    out << "picked_sets\n";

    for (ll idx : picked_indices)
    {
        out << "set " << idx << ": ";

        if (idx >= 0 && idx < (ll)sets.size())
        {
            for (ll x : sets[(size_t)idx])
            {
                out << x << " ";
            }
        }

        out << "\n";
    }

    out.close();
}