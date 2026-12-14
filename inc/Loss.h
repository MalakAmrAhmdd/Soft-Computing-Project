#pragma once
#include "Types.h"

// Abstract loss: measures the error of ONE sample and how to reduce it.
// Trainer and Evaluator only know this interface, so a new loss is a new subclass.
class Loss {
public:
    virtual ~Loss() = default;
    // Error value for one prediction.
    virtual double value(const Vector& prediction, const Vector& target) const = 0;
    // dLoss/dPrediction: the starting point of backpropagation.
    virtual Vector gradient(const Vector& prediction, const Vector& target) const = 0;
};

// Mean squared error: L = (1/m) * sum (o_j - y_j)^2
class MSELoss : public Loss {
public:
    double value(const Vector& prediction, const Vector& target) const override;
    Vector gradient(const Vector& prediction, const Vector& target) const override;
};
