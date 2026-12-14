#pragma once
#include <random>
#include <utility>
#include "Types.h"

// Holds inputs X and targets Y (row i of X belongs to row i of Y).
class Dataset {
public:
    Dataset(Matrix inputs, Matrix targets);   // validates shapes

    size_t size() const { return X.size(); }
    int inputSize() const  { return static_cast<int>(X.front().size()); }
    int outputSize() const { return static_cast<int>(Y.front().size()); }

    const Vector& input(size_t i) const  { return X.at(i); }
    const Vector& target(size_t i) const { return Y.at(i); }
    const Matrix& inputs() const  { return X; }
    const Matrix& targets() const { return Y; }

    // Reorders the samples randomly. Inputs and targets move together.
    void shuffle(std::mt19937& rng);
    // First part = trainRatio of the samples, second part = the rest.
    // Call shuffle() first if the data is ordered.
    std::pair<Dataset, Dataset> split(double trainRatio) const;

private:
    Matrix X, Y;
};
