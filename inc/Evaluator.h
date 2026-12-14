#pragma once
#include "Dataset.h"
#include "Loss.h"
#include "Model.h"

// Measures a model on a dataset. It only reads: weights are never changed.
class Evaluator {
public:
    // Average loss over all samples.
    double evaluate(Model& model, const Loss& loss, const Dataset& data) const;

    // Fraction of samples classified correctly (0..1).
    //  - one output : predicted class = (output >= threshold), compared with (target >= threshold)
    //  - many outputs: predicted class = index of the largest output, compared with the target's
    double accuracy(Model& model, const Dataset& data, double threshold = 0.5) const;
};
