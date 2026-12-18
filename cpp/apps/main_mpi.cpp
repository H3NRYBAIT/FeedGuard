// FeedGuard C++ MPI parallel pipeline (feature extraction stage).
// Usage: mpirun -np <N> main_mpi <input_csv> <output_csv>
#include <iostream>
#include <mpi.h>
#include "csv_io.hpp"
#include "feature_extraction_mpi.hpp"
#include "scoring.hpp"
#include "timer.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (argc < 3) {
        if (rank == 0) std::cerr << "Usage: mpirun -np N " << argv[0] << " <input_csv> <output_csv>\n";
        MPI_Finalize();
        return 1;
    }
    std::string input_path = argv[1];
    std::string output_path = argv[2];

    Timer total_timer;

    std::vector<RawRecord> records;
    double load_time = 0.0;
    if (rank == 0) {
        Timer load_timer;
        records = read_raw_csv(input_path);
        load_time = load_timer.elapsed_seconds();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    Timer feat_timer;
    std::vector<FeatureRow> features = extract_features_mpi(records, rank, world_size);
    MPI_Barrier(MPI_COMM_WORLD);
    double feat_time = feat_timer.elapsed_seconds();

    if (rank == 0) {
        // Scoring stage runs on rank 0 only in this version (the MPI paradigm
        // here targets feature extraction, the confirmed bottleneck stage).
        Timer score_timer;
        std::vector<ScoredRow> scored = score_iocs_sequential(features);
        double score_time = score_timer.elapsed_seconds();

        write_scored_csv(output_path, scored);
        double total_time = total_timer.elapsed_seconds();

        std::cout << "mode=mpi"
                  << " n_ranks=" << world_size
                  << " n_records=" << records.size()
                  << " n_iocs=" << features.size()
                  << " load_s=" << load_time
                  << " feature_extraction_s=" << feat_time
                  << " scoring_s=" << score_time
                  << " total_s=" << total_time << "\n";
    }

    MPI_Finalize();
    return 0;
}
