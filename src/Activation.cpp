#include "../inc/Activation.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace {
double sigmoid(double z)        { return 1.0 / (1.0 + std::exp(-z)); }
double sigmoidDeriv(double y)   { return y * (1.0 - y); }

double tanhFn(double z)         { return std::tanh(z); }
double tanhDeriv(double y)      { return 1.0 - y * y; }

double relu(double z)           { return z > 0.0 ? z : 0.0; }
double reluDeriv(double y)      { return y > 0.0 ? 1.0 : 0.0; }

double linear(double z)         { return z; }
double linearDeriv(double)      { return 1.0; }

std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}
}  // namespace

Activation::Activation(std::string n, Fn function, Fn derivativeFromOutput)
    : name(std::move(n)), fn(function), dfn(derivativeFromOutput) {
    if (!fn || !dfn)
        throw std::invalid_argument("Activation needs both a function and a derivative");
}

Activation ActivationFactory::create(const std::string& name) {
    const std::string key = toLower(name);
    if (key == "sigmoid") return Activation("sigmoid", sigmoid, sigmoidDeriv);
    if (key == "tanh")    return Activation("tanh", tanhFn, tanhDeriv);
    if (key == "relu")    return Activation("relu", relu, reluDeriv);
    if (key == "linear")  return Activation("linear", linear, linearDeriv);
    throw std::invalid_argument("Unknown activation: " + name);
}

bool ActivationFactory::exists(const std::string& name) {
    const auto names = availableNames();
    return std::find(names.begin(), names.end(), toLower(name)) != names.end();
}

std::vector<std::string> ActivationFactory::availableNames() {
    return {"sigmoid", "tanh", "relu", "linear"};
}
