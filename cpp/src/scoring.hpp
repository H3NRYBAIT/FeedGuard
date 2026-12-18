#pragma once
#include <vector>
#include "csv_io.hpp"

// Sequential scoring: StandardScaler -> IsolationForest + Autoencoder -> trust_score -> verdict.
// Direct port of models/scoring.py's score_iocs + flag_iocs.
std::vector<ScoredRow> score_iocs_sequential(const std::vector<FeatureRow>& features,
                                              double contamination = 0.08);

// OpenMP version: the two detectors (Isolation Forest, Autoencoder) are
// independent of each other, so they run as two OpenMP sections concurrently
// (task parallelism), and the Isolation Forest's own tree-building is itself
// parallelized internally (data parallelism) when n_threads > 2.
std::vector<ScoredRow> score_iocs_omp(const std::vector<FeatureRow>& features,
                                       double contamination, int n_threads);
