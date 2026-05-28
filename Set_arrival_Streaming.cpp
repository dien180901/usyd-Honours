#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;
using namespace std;
using namespace std::chrono; 
#include "/Users/dienma/Desktop/honours project/functions/streaming_set_cover.h"
#include "/Users/dienma/Desktop/honours project/functions/kwise_flip.h"
#include "/Users/dienma/Desktop/honours project/functions/helpers.h"

using namespace std;

std::vector<std::string> get_all_file_paths(
    const std::string& folder_path,
    const std::string& extension = "",
    bool recursive = true
) {
    std::vector<std::string> file_paths;

    fs::path folder(folder_path);

    if (!fs::exists(folder)) {
        throw std::runtime_error("Folder does not exist: " + folder_path);
    }

    if (!fs::is_directory(folder)) {
        throw std::runtime_error("Path is not a folder: " + folder_path);
    }

    if (recursive) {
        for (const auto& entry : fs::recursive_directory_iterator(folder)) {
            if (!entry.is_regular_file()) {
                continue;
            }

            fs::path file_path = entry.path();

            if (extension.empty() || file_path.extension() == extension) {
                file_paths.push_back(file_path.string());
            }
        }
    } else {
        for (const auto& entry : fs::directory_iterator(folder)) {
            if (!entry.is_regular_file()) {
                continue;
            }

            fs::path file_path = entry.path();

            if (extension.empty() || file_path.extension() == extension) {
                file_paths.push_back(file_path.string());
            }
        }
    }

    std::sort(file_paths.begin(), file_paths.end());

    return file_paths;
}

int Main_Experiment_Set_Cover(
    vector<string> files,
    string output_root_folder,
    double epsilon_algorithm
)
{
    double epsilon_prediction = 0.2;
    int kwise = 4;
    unsigned int seed = 123;

    string eps_tag =
        "eps_alg_" +
        to_string((int)(epsilon_algorithm * 100));

    string output_folder =
        output_root_folder +
        "/experiment_results_LAA_vs_Greedy_" +
        eps_tag;

    fs::create_directories(output_folder);

    string csv_path =
        output_folder + "/summary.csv";

    ofstream csv(csv_path);

    if (!csv.is_open()) {
        cerr << "Failed to open CSV: "
             << csv_path << "\n";
        return 1;
    }

    csv
    << "dataset,n,m,alpha,"
    << "epsilon_algorithm,"
    << "epsilon_prediction,"
    << "kwise,seed,"
    << "robust_valid,"
    << "consistent_valid,"
    << "laa_valid,"
    << "greedy_valid,"
    << "robust_picked,"
    << "consistent_picked,"
    << "laa_picked,"
    << "greedy_picked,"
    << "laa_type,"
    << "random_bits_file,"
    << "laa_solution_file,"
    << "greedy_solution_file\n";

    string log_path =
        output_folder + "/run_log.txt";

    ofstream log_file(log_path);

    if (!log_file.is_open()) {
        cerr << "Failed to open log file: "
             << log_path << "\n";
        return 1;
    }

    for (const string& filename : files) {

        try {

            log_file << "\n====================================\n";
            log_file << "Processing: " << filename << "\n";

            cout << "\n====================================\n";
            cout << "Processing: " << filename << "\n";

            vector<vector<ll>> sets =
                read_sets(filename);

            log_file << "Sets loaded: "
                     << sets.size()
                     << "\n";

            cout << "Sets loaded: "
                 << sets.size()
                 << "\n";

            if (sets.empty()) {
                log_file << "Empty dataset. Skipping.\n";
                cerr << "Empty dataset. Skipping.\n";
                continue;
            }

            auto [n, m] =
                get_instance_size(sets);

            log_file << "n = " << n
                     << " | m = " << m
                     << "\n";

            cout << "n = " << n
                 << " | m = " << m
                 << "\n";

            ll alpha = max(
                1LL,
                (ll)ceil(
                    sqrt((long double)n) /
                    (
                        log((long double)n) *
                        log(log((long double)n))
                    )
                )
            );

            log_file << "alpha = "
                     << alpha
                     << "\n";

            cout << "alpha = "
                 << alpha
                 << "\n";

            // =====================================================
            // ROBUST ALGORITHM
            // =====================================================

            auto robust_result =
                alpha_grouped_set_cover_dfg(
                    sets,
                    alpha
                );

            vector<ll> robust_indices =
                robust_result.first;

            log_file << "Robust picked: "
                     << robust_indices.size()
                     << "\n";

            cout << "Robust picked: "
                 << robust_indices.size()
                 << "\n";

            // =====================================================
            // GREEDY ALGORITHM
            // =====================================================

            auto greedy_result =
                greedy_set_cover_heap(
                    sets
                );

            vector<ll> greedy_indices =
                greedy_result.first;

            log_file << "Greedy picked: "
                     << greedy_indices.size()
                     << "\n";

            cout << "Greedy picked: "
                 << greedy_indices.size()
                 << "\n";

            // =====================================================
            // GENERATE PREDICTIONS FROM GREEDY SOLUTION
            // =====================================================

            DeterministicPredictionResult det =
                generate_deterministic_predictions(
                    sets,
                    greedy_indices
                );

            // =====================================================
            // FLIP PREDICTIONS
            // =====================================================

            FlipResult flipped =
                flip_predictions_kwise(
                    det.predictions_flat,
                    epsilon_prediction,
                    kwise,
                    seed
                );

            long double c_t =
                4.0L *
                sqrt(20.0L) *
                sqrt((long double)n);
            
            ll prediction_threshold_set =
                max(
                    1LL,
                    (ll)ceil(
                        c_t /
                        (
                            epsilon_algorithm *
                            epsilon_algorithm
                        )
                    )
                );
            log_file << "prediction_threshold_set = "
                     << prediction_threshold_set
                     << "\n";

            cout << "prediction_threshold_set = "
                 << prediction_threshold_set
                 << "\n";

            // =====================================================
            // CONSISTENT / LAA
            // =====================================================

            auto guided =
                prediction_guided_set_cover_with_dfg(
                    sets,
                    flipped.noisy_predictions,
                    prediction_threshold_set
                );

            vector<ll> consistent_indices =
                get<0>(guided);

            log_file << "Consistent picked: "
                     << consistent_indices.size()
                     << "\n";

            cout << "Consistent picked: "
                 << consistent_indices.size()
                 << "\n";

            // =====================================================
            // CHOOSE LAA = MIN(ROBUST, CONSISTENT)
            // =====================================================

            vector<ll> laa_indices;
            string laa_type;

            if (
                robust_indices.size() <=
                consistent_indices.size()
            ) {
                laa_indices = robust_indices;
                laa_type = "ROBUST";
            }
            else {
                laa_indices = consistent_indices;
                laa_type = "CONSISTENT";
            }

            log_file << "LAA picked: "
                     << laa_indices.size()
                     << "\n";

            log_file << "LAA source: "
                     << laa_type
                     << "\n";

            cout << "LAA picked: "
                 << laa_indices.size()
                 << "\n";

            cout << "LAA source: "
                 << laa_type
                 << "\n";

            // =====================================================
            // VALIDATION
            // =====================================================

            bool robust_valid =
                verify_set_cover(
                    sets,
                    robust_indices
                );

            bool consistent_valid =
                verify_set_cover(
                    sets,
                    consistent_indices
                );

            bool laa_valid =
                verify_set_cover(
                    sets,
                    laa_indices
                );

            bool greedy_valid =
                verify_set_cover(
                    sets,
                    greedy_indices
                );

            log_file << "robust_valid = "
                     << (robust_valid ? "YES" : "NO")
                     << "\n";

            log_file << "consistent_valid = "
                     << (consistent_valid ? "YES" : "NO")
                     << "\n";

            log_file << "laa_valid = "
                     << (laa_valid ? "YES" : "NO")
                     << "\n";

            log_file << "greedy_valid = "
                     << (greedy_valid ? "YES" : "NO")
                     << "\n";

            // =====================================================
            // FILE PATHS
            // =====================================================

            string dataset_name =
                fs::path(filename)
                .stem()
                .string();

            string solution_folder =
                output_folder +
                "/solutions";

            fs::create_directories(
                solution_folder
            );

            string random_bits_folder =
                output_folder +
                "/random_bits";

            fs::create_directories(
                random_bits_folder
            );

            string laa_solution_file =
                solution_folder +
                "/" +
                dataset_name +
                "_laa_solution.txt";

            string greedy_solution_file =
                solution_folder +
                "/" +
                dataset_name +
                "_greedy_solution.txt";

            string random_bits_file =
                random_bits_folder +
                "/" +
                dataset_name +
                "_random_bits.txt";

            save_solution_to_file(
                laa_solution_file,
                sets,
                laa_indices
            );

            save_solution_to_file(
                greedy_solution_file,
                sets,
                greedy_indices
            );

            // =====================================================
            // SAVE RANDOM BITS
            // =====================================================

            ofstream bit_out(
                random_bits_file
            );

            if (!bit_out.is_open()) {
                cerr << "Failed to open random bits file: "
                     << random_bits_file << "\n";

                log_file << "Failed to open random bits file: "
                         << random_bits_file << "\n";
            }
            else {
                bit_out
                << "dataset "
                << dataset_name
                << "\n";

                bit_out
                << "epsilon_algorithm "
                << epsilon_algorithm
                << "\n";

                bit_out
                << "epsilon_prediction "
                << epsilon_prediction
                << "\n";

                bit_out
                << "seed "
                << flipped.info.seed
                << "\n";

                bit_out
                << "prime "
                << flipped.info.prime
                << "\n";

                bit_out
                << "threshold "
                << flipped.info.threshold
                << "\n";

                bit_out
                << "kwise "
                << kwise
                << "\n";

                bit_out
                << "num_bits "
                << flipped.flip_bits.size()
                << "\n";

                bit_out
                << "bits\n";

                for (int b : flipped.flip_bits) {
                    bit_out << b << "\n";
                }

                bit_out.close();

                log_file << "Random bits saved to: "
                         << random_bits_file
                         << "\n";

                cout << "Random bits saved to: "
                     << random_bits_file
                     << "\n";
            }

            csv
            << dataset_name << ","
            << n << ","
            << m << ","
            << alpha << ","
            << epsilon_algorithm << ","
            << epsilon_prediction << ","
            << kwise << ","
            << seed << ","
            << (robust_valid ? "YES" : "NO") << ","
            << (consistent_valid ? "YES" : "NO") << ","
            << (laa_valid ? "YES" : "NO") << ","
            << (greedy_valid ? "YES" : "NO") << ","
            << robust_indices.size() << ","
            << consistent_indices.size() << ","
            << laa_indices.size() << ","
            << greedy_indices.size() << ","
            << laa_type << ","
            << random_bits_file << ","
            << laa_solution_file << ","
            << greedy_solution_file
            << "\n";

            log_file << "LAA solution saved to: "
                     << laa_solution_file
                     << "\n";

            log_file << "Greedy solution saved to: "
                     << greedy_solution_file
                     << "\n";

            log_file << "CSV row written.\n";

            cout << "CSV row written.\n";
        }

        catch (const exception& e) {
            log_file << "\nERROR processing "
                     << filename << "\n";
            log_file << e.what() << "\n";

            cerr << "\nERROR processing "
                 << filename << "\n";
            cerr << e.what() << "\n";
        }
    }

    csv.close();
    log_file.close();

    cout << "\nSummary CSV saved to:\n"
         << csv_path
         << "\n";

    cout << "Log saved to:\n"
         << log_path
         << "\n";

    return 0;
}
int main() {
    

    
    // vector<string> files =get_all_file_paths("Data/Real_Data") ;

    // Main_Experiment_Set_Cover(
    //     files,"Experiments/LAA_vs_Greedy_Set_Cover/Real_Data",0.2
    // );

    return 0;
}


