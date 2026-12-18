// FeedGuard C++ OpenMP parallel pipeline.
// Usage: main_omp <input_csv> <output_csv> <n_threads>
#include <iostream>
#include <cstdlib>
#include "csv_io.hpp"
#include "feature_extraction.hpp"
#include "scoring.hpp"
#include "timer.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <input_csv> <output_csv> <n_threads>\n";
        return 1;
    }
    std::string input_path = argv[1];
    std::string output_path = argv[2];
    int n_threads = std::atoi(argv[3]);

    Timer total_timer;

    Timer load_timer;
    std::vector<RawRecord> records = read_raw_csv(input_path);
    double load_time = load_timer.elapsed_seconds();

    Timer feat_timer;
    std::vector<FeatureRow> features = extract_features_omp(records, n_threads);
    double feat_time = feat_timer.elapsed_seconds();

    Timer score_timer;
    std::vector<ScoredRow> scored = score_iocs_omp(features, 0.08, n_threads);
    double score_time = score_timer.elapsed_seconds();

    write_scored_csv(output_path, scored);
    double total_time = total_timer.elapsed_seconds();

    std::cout << "mode=openmp"
              << " n_threads=" << n_threads
              << " n_records=" << records.size()
              << " n_iocs=" << features.size()
              << " load_s=" << load_time
              << " feature_extraction_s=" << feat_time
              << " scoring_s=" << score_time
              << " total_s=" << total_time << "\n";
    return 0;
}
