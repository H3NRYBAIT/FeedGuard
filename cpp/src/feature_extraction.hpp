#pragma once
#include <vector>
#include "ioc_record.hpp"
#include "csv_io.hpp"

// Sequential baseline: one-record-at-a-time feature engineering.
// Direct port of features/feature_extraction.py.
std::vector<FeatureRow> extract_features_sequential(const std::vector<RawRecord>& records);

// OpenMP data-parallel version: chunks unique IOCs across threads.
// Direct port of parallel/feature_extraction_parallel.py's decomposition,
// using #pragma omp parallel for instead of multiprocessing.Pool.
std::vector<FeatureRow> extract_features_omp(const std::vector<RawRecord>& records, int n_threads);
