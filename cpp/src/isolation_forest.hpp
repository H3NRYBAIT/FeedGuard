#pragma once
#include <vector>
#include <memory>

// Minimal from-scratch Isolation Forest (Liu, Ting & Zhou, 2008), built
// to replace sklearn's IsolationForest with no external ML dependency.
//
// Each tree is grown by repeatedly picking a random feature and a random
// split value between that feature's min/max within the current node's
// samples, until a max depth is reached or a node holds <= 1 sample.
// Anomaly score is based on the average path length to isolate a point
// across all trees, normalized the same way as the original paper
// (c(n) = average path length of unsuccessful BST search).
class IsolationForest {
public:
    IsolationForest(int n_estimators = 150, int max_samples = 256, unsigned seed = 42);

    // X is row-major, n_samples x n_features.
    void fit(const std::vector<double>& X, int n_samples, int n_features);

    // Returns the raw anomaly score per row (higher = more anomalous),
    // i.e. -1 * (2^(-avg_path_length / c(max_samples))) style score,
    // matching sklearn's "higher = more anomalous" convention after
    // the sign flip the caller applies (see scoring.cpp).
    std::vector<double> decision_function(const std::vector<double>& X, int n_samples) const;

    // Parallel variants: same algorithm, trees built/scored concurrently.
    void fit_omp(const std::vector<double>& X, int n_samples, int n_features, int n_threads);

private:
    struct Node {
        bool is_leaf = true;
        int split_feature = -1;
        double split_value = 0.0;
        int size = 0; // number of samples that reached this node (for leaf path-length correction)
        std::unique_ptr<Node> left, right;
    };

    int n_estimators_;
    int max_samples_;
    unsigned seed_;
    int n_features_ = 0;
    int height_limit_ = 0;
    std::vector<std::unique_ptr<Node>> trees_;

    std::unique_ptr<Node> build_tree(const std::vector<int>& indices, const std::vector<double>& X,
                                      int n_features, int depth, unsigned& rng_state) const;
    double path_length(const Node* node, const std::vector<double>& row, int n_features, int depth) const;
    static double c_factor(int n);
};
