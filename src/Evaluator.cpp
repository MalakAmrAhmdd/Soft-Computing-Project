#include "Evaluator.h"
#include <algorithm>

double Evaluator::evaluate(Model& model, const Loss& loss, const Dataset& data) const {
    double total = 0.0;
    for (size_t i = 0; i < data.size(); ++i)
        total += loss.value(model.forward(data.input(i)), data.target(i));   // forward only
    return total / data.size();
}

double Evaluator::accuracy(Model& model, const Dataset& data, double threshold) const {
    size_t correct = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        const Vector out = model.forward(data.input(i));
        const Vector& target = data.target(i);

        bool same;
        if (out.size() == 1) {
            same = (out[0] >= threshold) == (target[0] >= threshold);
        } else {
            auto argmax = [](const Vector& v) {
                return std::max_element(v.begin(), v.end()) - v.begin();
            };
            same = argmax(out) == argmax(target);
        }
        if (same) ++correct;
    }
    return static_cast<double>(correct) / data.size();
}
