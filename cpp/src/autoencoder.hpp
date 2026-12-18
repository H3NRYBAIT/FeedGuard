#pragma once
#include <vector>
#include <cstddef>

// Minimal n_features -> hidden_dim -> n_features autoencoder, trained with
// plain batch gradient descent. Direct port of SimpleAutoencoder in the old
// models/scoring.py (NumPy -> flat std::vector<double> matrices).
class Autoencoder {
public:
    explicit Autoencoder(int n_features, int hidden_dim = 3, double lr = 0.05, unsigned seed = 42);

    // X is row-major, n_samples x n_features_.
    void fit(const std::vector<double>& X, int n_samples, int epochs = 200);

    // Returns per-row mean squared reconstruction error (length n_samples).
    std::vector<double> reconstruction_error(const std::vector<double>& X, int n_samples) const;

private:
    int n_features_;
    int hidden_dim_;
    double lr_;
    std::vector<double> W1_, b1_, W2_, b2_; // W1: n_features_ x hidden_dim_, W2: hidden_dim_ x n_features_

    void forward(const std::vector<double>& X, int n_samples,
                 std::vector<double>& z1, std::vector<double>& h, std::vector<double>& out) const;
};
