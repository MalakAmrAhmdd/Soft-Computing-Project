#include "../inc/Dataset.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>

Dataset::Dataset(Matrix inputs, Matrix targets) : X(std::move(inputs)), Y(std::move(targets)) {
    if (X.empty() || X.size() != Y.size())
        throw std::invalid_argument("Dataset needs the same non-zero number of inputs and targets");
    for (size_t i = 0; i < X.size(); ++i) {
        if (X[i].size() != X[0].size() || X[i].empty())
            throw std::invalid_argument("All inputs must have the same non-zero length");
        if (Y[i].size() != Y[0].size() || Y[i].empty())
            throw std::invalid_argument("All targets must have the same non-zero length");
    }
}

void Dataset::shuffle(std::mt19937& rng) {
    std::vector<size_t> order(X.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    Matrix newX, newY;
    newX.reserve(X.size());
    newY.reserve(Y.size());
    for (size_t idx : order) {          // same permutation for X and Y keeps pairs together
        newX.push_back(X[idx]);
        newY.push_back(Y[idx]);
    }
    X = std::move(newX);
    Y = std::move(newY);
}

std::pair<Dataset, Dataset> Dataset::split(double trainRatio) const {
    if (trainRatio <= 0.0 || trainRatio >= 1.0)
        throw std::invalid_argument("trainRatio must be between 0 and 1 (exclusive)");
    size_t cut = static_cast<size_t>(X.size() * trainRatio);
    if (cut == 0 || cut == X.size())
        throw std::invalid_argument("Split would leave one part empty");

    Matrix xa(X.begin(), X.begin() + cut), xb(X.begin() + cut, X.end());
    Matrix ya(Y.begin(), Y.begin() + cut), yb(Y.begin() + cut, Y.end());
    return {Dataset(std::move(xa), std::move(ya)), Dataset(std::move(xb), std::move(yb))};
}
