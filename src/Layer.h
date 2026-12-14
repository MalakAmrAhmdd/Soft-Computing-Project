#pragma once
#include <random>
#include "Activation.h"
#include "Types.h"

// A group of neurons that all see the same input.
// Owns its weights and biases, and remembers what it needs for backpropagation.
class Layer {
public:
    Layer(int inputSize, int outputSize, const Activation& activation, std::mt19937& rng);

    // y = f(W*x + b). Caches input and output for the backward pass.
    const Vector& forward(const Vector& input);
    // gradOutput = dLoss/dOutput of this layer.
    // Accumulates dLoss/dW and dLoss/db, and returns dLoss/dInput for the previous layer.
    Vector backward(const Vector& gradOutput);
    // Updates weights with the AVERAGE gradient of the batch, then clears the gradients.
    void applyGradients(double learningRate, int batchSize);
    void clearGradients();

    int inputSize() const { return inSize; }
    int outputSize() const { return outSize; }
    const Activation& activation() const { return act; }

    // Access to parameters (used by ModelIO and by tests)
    Matrix& weights() { return W; }
    const Matrix& weights() const { return W; }
    Vector& biases() { return b; }
    const Vector& biases() const { return b; }
    const Matrix& gradWeights() const { return gradW; }
    const Vector& gradBiases() const { return gradB; }

private:
    int inSize, outSize;
    Activation act;
    Matrix W, gradW;       // [output neuron][input]
    Vector b, gradB;
    Vector lastInput, lastOutput;
};
