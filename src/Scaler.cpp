#include "Scaler.h"
#include <cmath>
#include <stdexcept>

void Scaler::fit(const Dataset& data) {
    const size_t features = static_cast<size_t>(data.inputSize());
    const double n = static_cast<double>(data.size());

    Vector m(features, 0.0), s(features, 0.0);
    for (size_t i = 0; i < data.size(); ++i)
        for (size_t f = 0; f < features; ++f) m[f] += data.input(i)[f];
    for (double& v : m) v /= n;

    for (size_t i = 0; i < data.size(); ++i)
        for (size_t f = 0; f < features; ++f) {
            double d = data.input(i)[f] - m[f];
            s[f] += d * d;
        }
    for (double& v : s) {
        v = std::sqrt(v / n);
        if (v < 1e-12) v = 1.0;      // constant feature: avoid dividing by zero (it becomes 0 after centering)
    }
    means = std::move(m);
    stddevs = std::move(s);
}

Vector Scaler::transform(const Vector& input) const {
    if (!isFitted()) throw std::logic_error("Scaler is not fitted");
    if (static_cast<int>(input.size()) != featureCount())
        throw std::invalid_argument("Input size does not match the scaler's feature count");
    Vector out(input.size());
    for (size_t f = 0; f < input.size(); ++f) out[f] = (input[f] - means[f]) / stddevs[f];
    return out;
}

Dataset Scaler::transformDataset(const Dataset& data) const {
    Matrix scaled;
    scaled.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) scaled.push_back(transform(data.input(i)));
    return Dataset(std::move(scaled), data.targets());
}

void Scaler::setParameters(Vector mean, Vector stddev) {
    if (mean.empty() || mean.size() != stddev.size())
        throw std::invalid_argument("Scaler needs mean and stddev of the same non-zero length");
    for (double s : stddev)
        if (!(s > 0.0) || !std::isfinite(s)) throw std::invalid_argument("Scaler stddev must be positive and finite");
    for (double m : mean)
        if (!std::isfinite(m)) throw std::invalid_argument("Scaler mean must be finite");
    means = std::move(mean);
    stddevs = std::move(stddev);
}
