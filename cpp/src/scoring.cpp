#include "scoring.hpp"
#include "isolation_forest.hpp"
#include "autoencoder.hpp"
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int N_FEATURE_COLUMNS = 5; // n_feeds, velocity, age_days, whois_age_days, volume_zscore

// Build the raw (unscaled) feature matrix, row-major, n_samples x 5.
std::vector<double> build_raw_matrix(const std::vector<FeatureRow>& features) {
    std::vector<double> X(features.size() * N_FEATURE_COLUMNS);
    for (size_t i = 0; i < features.size(); ++i) {
        const auto& f = features[i];
        X[i * N_FEATURE_COLUMNS + 0] = f.n_feeds;
        X[i * N_FEATURE_COLUMNS + 1] = f.velocity;
        X[i * N_FEATURE_COLUMNS + 2] = f.age_days;
        X[i * N_FEATURE_COLUMNS + 3] = f.whois_age_days;
        X[i * N_FEATURE_COLUMNS + 4] = f.volume_zscore;
    }
    return X;
}

// StandardScaler: zero mean, unit variance per column (ddof=0, matching sklearn's default).
void standardize(std::vector<double>& X, int n_samples, int n_features) {
    for (int j = 0; j < n_features; ++j) {
        double mean = 0.0;
        for (int i = 0; i < n_samples; ++i) mean += X[i * n_features + j];
        mean /= n_samples;

        double var = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            double d = X[i * n_features + j] - mean;
            var += d * d;
        }
        var /= n_samples;
        double stddev = std::sqrt(var);
        if (stddev <= 1e-12) stddev = 1.0;

        for (int i = 0; i < n_samples; ++i) {
            X[i * n_features + j] = (X[i * n_features + j] - mean) / stddev;
        }
    }
}

std::vector<double> minmax_normalize(const std::vector<double>& scores) {
    double lo = *std::min_element(scores.begin(), scores.end());
    double hi = *std::max_element(scores.begin(), scores.end());
    std::vector<double> out(scores.size());
    if (hi - lo < 1e-9) {
        std::fill(out.begin(), out.end(), 0.0);
        return out;
    }
    for (size_t i = 0; i < scores.size(); ++i) out[i] = (scores[i] - lo) / (hi - lo);
    return out;
}

std::string classify(double score, double quarantine_threshold = 0.2, double analyst_flag_threshold = 0.4) {
    if (score < quarantine_threshold) return "quarantine";
    if (score < analyst_flag_threshold) return "analyst_flag";
    return "trusted";
}

std::vector<ScoredRow> assemble(const std::vector<FeatureRow>& features,
                                 const std::vector<double>& iso_norm,
                                 const std::vector<double>& ae_norm) {
    std::vector<ScoredRow> result(features.size());
    for (size_t i = 0; i < features.size(); ++i) {
        double trust = 1.0 - 0.5 * (iso_norm[i] + ae_norm[i]);
        result[i].features = features[i];
        result[i].iso_forest_score = iso_norm[i];
        result[i].autoencoder_score = ae_norm[i];
        result[i].trust_score = trust;
        result[i].verdict = classify(trust);
    }
    return result;
}

} // namespace

std::vector<ScoredRow> score_iocs_sequential(const std::vector<FeatureRow>& features, double contamination) {
    int n = static_cast<int>(features.size());
    std::vector<double> X = build_raw_matrix(features);
    standardize(X, n, N_FEATURE_COLUMNS);

    IsolationForest iso(150, 256, 42);
    iso.fit(X, n, N_FEATURE_COLUMNS);
    std::vector<double> iso_scores = iso.decision_function(X, n); // higher = more anomalous already
    std::vector<double> iso_norm = minmax_normalize(iso_scores);

    Autoencoder ae(N_FEATURE_COLUMNS);
    ae.fit(X, n, 200);
    std::vector<double> ae_errors = ae.reconstruction_error(X, n);
    std::vector<double> ae_norm = minmax_normalize(ae_errors);

    (void)contamination; // contamination only affects sklearn's internal threshold; score itself is unaffected here
    return assemble(features, iso_norm, ae_norm);
}

std::vector<ScoredRow> score_iocs_omp(const std::vector<FeatureRow>& features, double contamination, int n_threads) {
    int n = static_cast<int>(features.size());
    std::vector<double> X = build_raw_matrix(features);
    standardize(X, n, N_FEATURE_COLUMNS);

    std::vector<double> iso_scores, ae_errors;

#ifdef _OPENMP
    omp_set_nested(1);
#endif

    // Task parallelism: the Isolation Forest and Autoencoder are independent
    // of each other's output, so they run as two concurrent OpenMP sections.
    // Isolation Forest additionally gets its own data-parallel tree-building
    // (see isolation_forest.cpp), using the remaining threads.
    int iso_threads = std::max(1, n_threads - 1);

    #pragma omp parallel sections default(none) \
        shared(X, n, iso_scores, ae_errors, iso_threads)
    {
        #pragma omp section
        {
            IsolationForest iso(150, 256, 42);
            iso.fit_omp(X, n, N_FEATURE_COLUMNS, iso_threads);
            iso_scores = iso.decision_function(X, n);
        }
        #pragma omp section
        {
            Autoencoder ae(N_FEATURE_COLUMNS);
            ae.fit(X, n, 200);
            ae_errors = ae.reconstruction_error(X, n);
        }
    }

    std::vector<double> iso_norm = minmax_normalize(iso_scores);
    std::vector<double> ae_norm = minmax_normalize(ae_errors);

    (void)contamination;
    return assemble(features, iso_norm, ae_norm);
}
