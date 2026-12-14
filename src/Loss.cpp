#include "../inc/Loss.h"
#include <stdexcept>

namespace {
void checkSizes(const Vector& p, const Vector& t) {
    if (p.size() != t.size() || p.empty())
        throw std::invalid_argument("Prediction and target must be non-empty and the same size");
}
}  // namespace

double MSELoss::value(const Vector& prediction, const Vector& target) const {
    checkSizes(prediction, target);
    double sum = 0.0;
    for (size_t j = 0; j < prediction.size(); ++j) {
        double d = prediction[j] - target[j];
        sum += d * d;
    }
    return sum / prediction.size();
}

Vector MSELoss::gradient(const Vector& prediction, const Vector& target) const {
    checkSizes(prediction, target);
    const double m = static_cast<double>(prediction.size());
    Vector grad(prediction.size());
    for (size_t j = 0; j < prediction.size(); ++j)
        grad[j] = 2.0 * (prediction[j] - target[j]) / m;   // d/do of (1/m)(o-y)^2
    return grad;
}
