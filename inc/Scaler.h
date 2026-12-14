#pragma once
#include "Dataset.h"
#include "Types.h"

// Standardizes input features: (x - mean) / stddev, per feature.
// The mean and stddev are learned from the TRAINING data and then reused unchanged
// for every later input, so training and prediction see the same scaling.
class Scaler {
public:
    Scaler() = default;                       // starts "not fitted": no scaling

    // Learns mean and standard deviation of every input feature (targets are ignored).
    void fit(const Dataset& data);

    Vector transform(const Vector& input) const;
    // A new Dataset with scaled inputs; the targets are copied unchanged.
    Dataset transformDataset(const Dataset& data) const;

    bool isFitted() const { return !means.empty(); }
    int featureCount() const { return static_cast<int>(means.size()); }
    const Vector& mean() const { return means; }
    const Vector& stddev() const { return stddevs; }

    // Restores a fitted scaler (used when loading a model file).
    void setParameters(Vector mean, Vector stddev);

private:
    Vector means, stddevs;
};
