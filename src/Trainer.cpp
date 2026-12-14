#include "Trainer.h"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>

Trainer::Trainer(Model& m, const Loss& l, const Hyperparameters& h) : model(m), loss(l), hp(h) {
    hp.validate();                                   // fail early on impossible settings
}

TrainingHistory Trainer::train(const Dataset& data) {
    TrainingHistory history;
    std::mt19937 rng(hp.seed);                       // same seed -> same visiting order every run

    const size_t n = data.size();
    const size_t batchSize = static_cast<size_t>(hp.batchSize);

    // We shuffle INDICES, never the dataset itself: cheap, and inputs/targets stay paired.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);

    for (int epoch = 1; epoch <= hp.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);     // new order every epoch
        double epochLoss = 0.0;

        for (size_t start = 0; start < n; start += batchSize) {
            const size_t end = std::min(start + batchSize, n);   // last batch may be smaller

            for (size_t k = start; k < end; ++k) {
                const size_t idx = order[k];
                const Vector& target = data.target(idx);

                Vector output = model.forward(data.input(idx));          // 1. forward
                epochLoss += loss.value(output, target);                 // 2. measure the error
                model.backward(loss.gradient(output, target));           // 3. backpropagate
            }
            // 4. one update per batch, using the average of the batch's gradients
            model.updateWeights(hp.learningRate, static_cast<int>(end - start));
        }

        history.add(epochLoss / n);
        if (hp.verbose && (epoch == 1 || epoch % 100 == 0 || epoch == hp.epochs))
            std::cout << "epoch " << epoch << "/" << hp.epochs
                      << "  loss " << history.finalLoss() << "\n";
    }
    return history;
}
