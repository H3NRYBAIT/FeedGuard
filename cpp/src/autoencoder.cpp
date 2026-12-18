#include "autoencoder.hpp"
#include <random>
#include <algorithm>
#include <cmath>

Autoencoder::Autoencoder(int n_features, int hidden_dim, double lr, unsigned seed)
    : n_features_(n_features), hidden_dim_(hidden_dim), lr_(lr),
      W1_(n_features * hidden_dim), b1_(hidden_dim, 0.0),
      W2_(hidden_dim * n_features), b2_(n_features, 0.0)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.3);
    for (auto& v : W1_) v = dist(rng);
    for (auto& v : W2_) v = dist(rng);
}

static inline double relu(double x) { return x > 0.0 ? x : 0.0; }
static inline double relu_grad(double x) { return x > 0.0 ? 1.0 : 0.0; }

void Autoencoder::forward(const std::vector<double>& X, int n_samples,
                           std::vector<double>& z1, std::vector<double>& h, std::vector<double>& out) const {
    z1.assign(n_samples * hidden_dim_, 0.0);
    h.assign(n_samples * hidden_dim_, 0.0);
    out.assign(n_samples * n_features_, 0.0);

    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < hidden_dim_; ++j) {
            double acc = b1_[j];
            for (int k = 0; k < n_features_; ++k)
                acc += X[i * n_features_ + k] * W1_[k * hidden_dim_ + j];
            z1[i * hidden_dim_ + j] = acc;
            h[i * hidden_dim_ + j] = relu(acc);
        }
        for (int j = 0; j < n_features_; ++j) {
            double acc = b2_[j];
            for (int k = 0; k < hidden_dim_; ++k)
                acc += h[i * hidden_dim_ + k] * W2_[k * n_features_ + j];
            out[i * n_features_ + j] = acc;
        }
    }
}

void Autoencoder::fit(const std::vector<double>& X, int n_samples, int epochs) {
    std::vector<double> z1, h, out;
    std::vector<double> error(n_samples * n_features_);
    std::vector<double> dW1(n_features_ * hidden_dim_), db1(hidden_dim_);
    std::vector<double> dW2(hidden_dim_ * n_features_), db2(n_features_);
    std::vector<double> dh(n_samples * hidden_dim_), dz1(n_samples * hidden_dim_);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        forward(X, n_samples, z1, h, out);

        for (int idx = 0; idx < n_samples * n_features_; ++idx)
            error[idx] = 2.0 * (out[idx] - X[idx]) / n_samples; // loss_grad

        std::fill(dW2.begin(), dW2.end(), 0.0);
        std::fill(db2.begin(), db2.end(), 0.0);
        for (int i = 0; i < n_samples; ++i)
            for (int j = 0; j < n_features_; ++j) {
                double g = error[i * n_features_ + j];
                db2[j] += g;
                for (int k = 0; k < hidden_dim_; ++k)
                    dW2[k * n_features_ + j] += h[i * hidden_dim_ + k] * g;
            }

        for (int i = 0; i < n_samples; ++i)
            for (int k = 0; k < hidden_dim_; ++k) {
                double acc = 0.0;
                for (int j = 0; j < n_features_; ++j)
                    acc += error[i * n_features_ + j] * W2_[k * n_features_ + j];
                dh[i * hidden_dim_ + k] = acc;
                dz1[i * hidden_dim_ + k] = acc * relu_grad(z1[i * hidden_dim_ + k]);
            }

        std::fill(dW1.begin(), dW1.end(), 0.0);
        std::fill(db1.begin(), db1.end(), 0.0);
        for (int i = 0; i < n_samples; ++i)
            for (int k = 0; k < hidden_dim_; ++k) {
                double g = dz1[i * hidden_dim_ + k];
                db1[k] += g;
                for (int f = 0; f < n_features_; ++f)
                    dW1[f * hidden_dim_ + k] += X[i * n_features_ + f] * g;
            }

        for (size_t i = 0; i < W1_.size(); ++i) W1_[i] -= lr_ * dW1[i];
        for (size_t i = 0; i < b1_.size(); ++i) b1_[i] -= lr_ * db1[i];
        for (size_t i = 0; i < W2_.size(); ++i) W2_[i] -= lr_ * dW2[i];
        for (size_t i = 0; i < b2_.size(); ++i) b2_[i] -= lr_ * db2[i];
    }
}

std::vector<double> Autoencoder::reconstruction_error(const std::vector<double>& X, int n_samples) const {
    std::vector<double> z1, h, out;
    forward(X, n_samples, z1, h, out);
    std::vector<double> errs(n_samples, 0.0);
    for (int i = 0; i < n_samples; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n_features_; ++j) {
            double d = out[i * n_features_ + j] - X[i * n_features_ + j];
            sum += d * d;
        }
        errs[i] = sum / n_features_;
    }
    return errs;
}
