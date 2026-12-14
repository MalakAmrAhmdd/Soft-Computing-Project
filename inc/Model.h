#pragma once
#include "Types.h"

// The minimum a trainable model must offer.
// Trainer and Evaluator depend only on this interface, so they work with
// any model type (this network, or a different one added later).
class Model {
public:
    virtual ~Model() = default;

    // Input -> output. (Not const: layers remember values for backpropagation.)
    virtual Vector forward(const Vector& input) = 0;
    // Backpropagates dLoss/dOutput through the model, accumulating gradients.
    // Returns dLoss/dInput.
    virtual Vector backward(const Vector& gradOutput) = 0;
    // Applies the gradients accumulated over `batchSize` samples, then clears them.
    virtual void updateWeights(double learningRate, int batchSize) = 0;
};
