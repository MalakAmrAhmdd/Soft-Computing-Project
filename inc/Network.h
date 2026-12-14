#pragma once
#include <vector>
#include "Layer.h"
#include "Model.h"
#include "NetworkConfig.h"
#include "Types.h"

// A feed-forward network: a chain of Layers built from a NetworkConfig.
class Network : public Model {
public:
    // Builds and randomly initializes the layers. Throws if the config is invalid
    // or names an unknown activation. The same seed gives the same initial weights.
    explicit Network(const NetworkConfig& config, unsigned seed = 42);

    Vector forward(const Vector& input) override;
    Vector backward(const Vector& gradOutput) override;
    void updateWeights(double learningRate, int batchSize) override;

    Vector predict(const Vector& input) { return forward(input); }

    const NetworkConfig& getConfig() const { return config; }
    size_t numLayers() const { return layers.size(); }
    Layer& layer(size_t i) { return layers.at(i); }
    const Layer& layer(size_t i) const { return layers.at(i); }

private:
    NetworkConfig config;
    std::vector<Layer> layers;
};
