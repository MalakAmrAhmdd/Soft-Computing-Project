#pragma once
#include <stdexcept>
#include <string>
#include <vector>

// Describes an architecture; it does not build anything itself.
// Example: layerSizes {8, 6, 1} with activationNames {"tanh", "sigmoid"}
//          = 8 inputs -> 6 hidden neurons (tanh) -> 1 output (sigmoid).
struct NetworkConfig {
    std::vector<int> layerSizes;                 // includes the input layer
    std::vector<std::string> activationNames;    // one per layer AFTER the input

    int inputSize() const  { return layerSizes.front(); }
    int outputSize() const { return layerSizes.back(); }
    // Number of weight layers (= layerSizes.size() - 1)
    size_t numLayers() const { return layerSizes.empty() ? 0 : layerSizes.size() - 1; }

    // Checks the structure only. Whether each activation NAME exists is
    // checked by ActivationFactory when the network is built, so this
    // struct stays independent of every other class.
    void validate() const {
        if (layerSizes.size() < 2)
            throw std::invalid_argument("A network needs at least an input and an output layer");
        for (int s : layerSizes)
            if (s <= 0) throw std::invalid_argument("Layer sizes must be positive");
        if (activationNames.size() != layerSizes.size() - 1)
            throw std::invalid_argument("Need exactly one activation per layer after the input");
    }
};
