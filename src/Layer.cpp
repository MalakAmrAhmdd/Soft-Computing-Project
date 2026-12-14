#include "Layer.h"
#include <cmath>
#include <stdexcept>

Layer::Layer(int inputSize, int outputSize, const Activation& activation, std::mt19937& rng)
    : inSize(inputSize), outSize(outputSize), act(activation),
      W(outputSize > 0 ? outputSize : 0, Vector(inputSize > 0 ? inputSize : 0)),
      gradW(W.size(), Vector(inputSize > 0 ? inputSize : 0, 0.0)),
      b(W.size(), 0.0), gradB(W.size(), 0.0) {
    if (inputSize <= 0 || outputSize <= 0)
        throw std::invalid_argument("Layer sizes must be positive");

    // Xavier/Glorot initialization: keeps the size of signals stable from layer to layer,
    // so sigmoid/tanh neurons do not start saturated.
    const double limit = std::sqrt(6.0 / (inputSize + outputSize));
    std::uniform_real_distribution<double> dist(-limit, limit);
    for (auto& row : W)
        for (double& w : row) w = dist(rng);
}

const Vector& Layer::forward(const Vector& input) {
    if (static_cast<int>(input.size()) != inSize)
        throw std::invalid_argument("Layer input has the wrong size");

    lastInput = input;
    lastOutput.assign(outSize, 0.0);
    for (int j = 0; j < outSize; ++j) {
        double z = b[j];                                  // z_j = b_j + sum_i W_ji * x_i
        for (int i = 0; i < inSize; ++i) z += W[j][i] * input[i];
        lastOutput[j] = act.apply(z);                     // y_j = f(z_j)
    }
    return lastOutput;
}

Vector Layer::backward(const Vector& gradOutput) {
    if (static_cast<int>(gradOutput.size()) != outSize)
        throw std::invalid_argument("Layer gradient has the wrong size");
    if (static_cast<int>(lastInput.size()) != inSize)
        throw std::logic_error("backward() called before forward()");

    Vector gradInput(inSize, 0.0);
    for (int j = 0; j < outSize; ++j) {
        // Chain rule: dL/dz_j = dL/dy_j * f'(z_j)
        const double delta = gradOutput[j] * act.derivative(lastOutput[j]);
        gradB[j] += delta;                                // dL/db_j = delta_j
        for (int i = 0; i < inSize; ++i) {
            gradW[j][i] += delta * lastInput[i];          // dL/dW_ji = delta_j * x_i
            gradInput[i] += W[j][i] * delta;              // dL/dx_i  = sum_j W_ji * delta_j
        }
    }
    return gradInput;
}

void Layer::applyGradients(double learningRate, int batchSize) {
    if (batchSize < 1) throw std::invalid_argument("batchSize must be >= 1");
    const double scale = learningRate / batchSize;        // average over the batch
    for (int j = 0; j < outSize; ++j) {
        for (int i = 0; i < inSize; ++i) W[j][i] -= scale * gradW[j][i];
        b[j] -= scale * gradB[j];
    }
    clearGradients();
}

void Layer::clearGradients() {
    for (auto& row : gradW)
        for (double& g : row) g = 0.0;
    for (double& g : gradB) g = 0.0;
}
