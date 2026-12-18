#pragma once
#include <vector>
#include "ioc_record.hpp"
#include "csv_io.hpp"

// MPI data-parallel version: rank 0 builds the shared bucket statistics and
// broadcasts them, then scatters unique IOCs across ranks; each rank computes
// features for its slice; rank 0 gathers all results back.
// Must be called with MPI already initialized. Returns the full result only
// on rank 0 (an empty vector on other ranks).
std::vector<FeatureRow> extract_features_mpi(const std::vector<RawRecord>& records_on_rank0,
                                              int rank, int world_size);
