#pragma once
#include <string>
#include <vector>

// One non-linearity: a function and its derivative.
// The derivative is written in terms of the OUTPUT y = apply(z), so
// backpropagation can reuse the value already computed in the forward pass.
class Activation {
public:
    using Fn = double (*)(double);

    Activation(std::string name, Fn function, Fn derivativeFromOutput);

    double apply(double z) const { return fn(z); }
    double derivative(double y) const { return dfn(y); }
    const std::string& getName() const { return name; }

private:
    std::string name;
    Fn fn;
    Fn dfn;
};

// Turns a name such as "tanh" into an Activation object.
// Used when building a network and when loading one from a file.
class ActivationFactory {
public:
    static Activation create(const std::string& name);   // throws on unknown name
    static bool exists(const std::string& name);
    static std::vector<std::string> availableNames();
};
