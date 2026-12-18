#include "isolation_forest.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

IsolationForest::IsolationForest(int n_estimators, int max_samples, unsigned seed)
    : n_estimators_(n_estimators), max_samples_(max_samples), seed_(seed) {}

double IsolationForest::c_factor(int n) {
    if (n <= 1) return 0.0;
    if (n == 2) return 1.0;
    // c(n) = 2*H(n-1) - 2*(n-1)/n, with H(i) the harmonic number approximated
    // via Euler-Mascheroni (same formula the original IF paper and sklearn use).
    double H = std::log(static_cast<double>(n - 1)) + 0.5772156649;
    return 2.0 * H - (2.0 * (n - 1) / n);
}

// Simple xorshift-style splitmix generator per tree, seeded deterministically
// from seed_ + tree index, so runs are reproducible and independent of thread
// scheduling order (needed for the OpenMP variant to be deterministic-ish).
static inline unsigned next_rand(unsigned& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static inline double rand_uniform(unsigned& state) {
    return (next_rand(state) & 0xFFFFFF) / static_cast<double>(0xFFFFFF);
}

std::unique_ptr<IsolationForest::Node> IsolationForest::build_tree(
    const std::vector<int>& indices, const std::vector<double>& X,
    int n_features, int depth, unsigned& rng_state) const
{
    auto node = std::make_unique<Node>();
    node->size = static_cast<int>(indices.size());

    if (depth >= height_limit_ || indices.size() <= 1) {
        node->is_leaf = true;
        return node;
    }

    int feature = static_cast<int>(rand_uniform(rng_state) * n_features) % n_features;

    double lo = X[indices[0] * n_features + feature];
    double hi = lo;
    for (int idx : indices) {
        double v = X[idx * n_features + feature];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    if (lo == hi) {
        node->is_leaf = true;
        return node;
    }

    double split = lo + rand_uniform(rng_state) * (hi - lo);

    std::vector<int> left_idx, right_idx;
    for (int idx : indices) {
        if (X[idx * n_features + feature] < split) left_idx.push_back(idx);
        else right_idx.push_back(idx);
    }
    if (left_idx.empty() || right_idx.empty()) {
        node->is_leaf = true;
        return node;
    }

    node->is_leaf = false;
    node->split_feature = feature;
    node->split_value = split;
    node->left = build_tree(left_idx, X, n_features, depth + 1, rng_state);
    node->right = build_tree(right_idx, X, n_features, depth + 1, rng_state);
    return node;
}

void IsolationForest::fit(const std::vector<double>& X, int n_samples, int n_features) {
    n_features_ = n_features;
    int sub_size = std::min(max_samples_, n_samples);
    height_limit_ = static_cast<int>(std::ceil(std::log2(std::max(2, sub_size))));

    trees_.clear();
    trees_.resize(n_estimators_);

    for (int t = 0; t < n_estimators_; ++t) {
        unsigned rng_state = seed_ + static_cast<unsigned>(t) * 2654435761u + 1u;
        std::vector<int> all_indices(n_samples);
        std::iota(all_indices.begin(), all_indices.end(), 0);

        std::vector<int> sample_indices;
        if (sub_size >= n_samples) {
            sample_indices = all_indices;
        } else {
            // Partial Fisher-Yates to draw sub_size indices without replacement.
            for (int i = 0; i < sub_size; ++i) {
                int j = i + static_cast<int>(rand_uniform(rng_state) * (n_samples - i));
                std::swap(all_indices[i], all_indices[j]);
            }
            sample_indices.assign(all_indices.begin(), all_indices.begin() + sub_size);
        }

        trees_[t] = build_tree(sample_indices, X, n_features, 0, rng_state);
    }
}

void IsolationForest::fit_omp(const std::vector<double>& X, int n_samples, int n_features, int n_threads) {
    n_features_ = n_features;
    int sub_size = std::min(max_samples_, n_samples);
    height_limit_ = static_cast<int>(std::ceil(std::log2(std::max(2, sub_size))));

    trees_.clear();
    trees_.resize(n_estimators_);

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    // Embarrassingly parallel: each of the n_estimators_ trees is built
    // independently of all the others, so OpenMP just hands tree indices
    // out across threads (dynamic schedule since tree build cost varies).
    #pragma omp parallel for schedule(dynamic) default(none) \
        shared(X, n_samples, n_features, sub_size)
    for (int t = 0; t < n_estimators_; ++t) {
        unsigned rng_state = seed_ + static_cast<unsigned>(t) * 2654435761u + 1u;
        std::vector<int> all_indices(n_samples);
        std::iota(all_indices.begin(), all_indices.end(), 0);

        std::vector<int> sample_indices;
        if (sub_size >= n_samples) {
            sample_indices = all_indices;
        } else {
            for (int i = 0; i < sub_size; ++i) {
                int j = i + static_cast<int>(rand_uniform(rng_state) * (n_samples - i));
                std::swap(all_indices[i], all_indices[j]);
            }
            sample_indices.assign(all_indices.begin(), all_indices.begin() + sub_size);
        }

        trees_[t] = build_tree(sample_indices, X, n_features, 0, rng_state);
    }
}

double IsolationForest::path_length(const Node* node, const std::vector<double>& row, int n_features, int depth) const {
    if (node->is_leaf) {
        return depth + c_factor(node->size);
    }
    if (row[node->split_feature] < node->split_value) {
        return path_length(node->left.get(), row, n_features, depth + 1);
    }
    return path_length(node->right.get(), row, n_features, depth + 1);
}

std::vector<double> IsolationForest::decision_function(const std::vector<double>& X, int n_samples) const {
    std::vector<double> scores(n_samples);
    double c_n = c_factor(max_samples_);
    if (c_n <= 0.0) c_n = 1.0;

    std::vector<double> row(n_features_);
    for (int i = 0; i < n_samples; ++i) {
        double total_path = 0.0;
        for (int j = 0; j < n_features_; ++j) row[j] = X[i * n_features_ + j];
        for (const auto& tree : trees_) {
            total_path += path_length(tree.get(), row, n_features_, 0);
        }
        double avg_path = total_path / trees_.size();
        // Standard IF anomaly score: s(x) = 2^(-avg_path/c(n)). Higher = more anomalous.
        scores[i] = std::pow(2.0, -avg_path / c_n);
    }
    return scores;
}
