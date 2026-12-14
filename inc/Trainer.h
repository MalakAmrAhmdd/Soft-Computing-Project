#pragma once
#include "Dataset.h"
#include "Hyperparameters.h"
#include "Loss.h"
#include "Model.h"
#include "TrainingHistory.h"

// Runs the training loop for ANY Model, with ANY Loss.
class Trainer {
public:
    // Keeps references: the model, loss and hyperparameters' owner must outlive the Trainer.
    Trainer(Model& model, const Loss& loss, const Hyperparameters& hyperparameters);

    // Trains for hp.epochs epochs and returns the average loss of every epoch.
    // The dataset is only read: its order is never changed. The order in which samples
    // are visited is reshuffled every epoch from hp.seed, so a run is reproducible.
    TrainingHistory train(const Dataset& data);

private:
    Model& model;
    const Loss& loss;
    Hyperparameters hp;
};
