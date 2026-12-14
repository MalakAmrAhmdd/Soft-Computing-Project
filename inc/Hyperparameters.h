#pragma once
#include <stdexcept>

// Values the USER chooses (the model does not learn them).
// Keeping them here means nothing is hard-coded inside the algorithm.
struct Hyperparameters {
    double   learningRate = 0.1;
    int      epochs       = 1000;
    int      batchSize    = 1;      // 1 = pure SGD, N = mini-batch, dataset size = full batch
    unsigned seed         = 42;     // makes initialization and shuffling reproducible
    bool     verbose      = false;  // print progress while training

    void validate() const {
        if (learningRate <= 0.0) throw std::invalid_argument("learningRate must be > 0");
        if (epochs < 1)          throw std::invalid_argument("epochs must be >= 1");
        if (batchSize < 1)       throw std::invalid_argument("batchSize must be >= 1");
    }
};
