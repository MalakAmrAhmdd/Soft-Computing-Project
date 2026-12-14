#include "Network.h"
#include <stdexcept>

Network::Network(const NetworkConfig& cfg, unsigned seed) : config(cfg) {
    config.validate();                         // structure: sizes and number of activations

    std::mt19937 rng(seed);                    // one generator, shared by all layers
    for (size_t i = 0; i < config.numLayers(); ++i) {
        // The factory throws on an unknown name.
        Activation act = ActivationFactory::create(config.activationNames[i]);
        config.activationNames[i] = act.getName();   // store the canonical (lower-case) name
        layers.emplace_back(config.layerSizes[i], config.layerSizes[i + 1], act, rng);
    }
}

Vector Network::forward(const Vector& input) {
    if (static_cast<int>(input.size()) != config.inputSize())
        throw std::invalid_argument("Input size does not match the network's input layer");
    Vector out = input;
    for (auto& layer : layers) out = layer.forward(out);    // output of one layer feeds the next
    return out;
}

Vector Network::backward(const Vector& gradOutput) {
    Vector grad = gradOutput;
    for (size_t i = layers.size(); i-- > 0;)                // last layer first
        grad = layers[i].backward(grad);
    return grad;
}

void Network::updateWeights(double learningRate, int batchSize) {
    for (auto& layer : layers) layer.applyGradients(learningRate, batchSize);
}
