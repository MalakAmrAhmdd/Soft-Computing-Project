#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <random>

#include "Dataset.h"
#include "Evaluator.h"
#include "Hyperparameters.h"
#include "Loss.h"
#include "Model.h"
#include "ModelIO.h"
#include "Network.h"
#include "NetworkConfig.h"
#include "Scaler.h"
#include "Trainer.h"
#include "TrainingHistory.h"
#include "Types.h"

namespace nb = nanobind;

NB_MODULE(soft_project, m) {
    m.doc() = "soft_project neural-network bindings";

    nb::class_<NetworkConfig>(m, "NetworkConfig")
        .def(nb::init<std::vector<int>, std::vector<std::string>>())
        .def_rw("layer_sizes", &NetworkConfig::layerSizes)
        .def_rw("activation_names", &NetworkConfig::activationNames)
        .def("input_size", &NetworkConfig::inputSize)
        .def("output_size", &NetworkConfig::outputSize)
        .def("num_layers", &NetworkConfig::numLayers)
        .def("validate", &NetworkConfig::validate);

    nb::class_<Hyperparameters>(m, "Hyperparameters")
        .def(nb::init<>())
        .def_rw("learning_rate", &Hyperparameters::learningRate)
        .def_rw("epochs", &Hyperparameters::epochs)
        .def_rw("batch_size", &Hyperparameters::batchSize)
        .def_rw("seed", &Hyperparameters::seed)
        .def_rw("verbose", &Hyperparameters::verbose)
        .def("validate", &Hyperparameters::validate);

    nb::class_<TrainingHistory>(m, "TrainingHistory")
        .def("epochs", &TrainingHistory::epochs)
        .def_prop_ro("epoch_losses", &TrainingHistory::epochLosses)
        .def("final_loss", &TrainingHistory::finalLoss);

    nb::class_<Dataset>(m, "Dataset")
        .def(nb::init<Matrix, Matrix>())
        .def("size", &Dataset::size)
        .def("input_size", &Dataset::inputSize)
        .def("output_size", &Dataset::outputSize)
        .def("input", &Dataset::input)
        .def("target", &Dataset::target)
        .def_prop_ro("inputs", &Dataset::inputs)
        .def_prop_ro("targets", &Dataset::targets)
        .def("shuffle", [](Dataset& data, unsigned seed) {
            std::mt19937 rng(seed);
            data.shuffle(rng);
        })
        .def("split", &Dataset::split);

    nb::class_<Scaler>(m, "Scaler")
        .def(nb::init<>())
        .def("fit", &Scaler::fit)
        .def("transform", &Scaler::transform)
        .def("transform_dataset", &Scaler::transformDataset)
        .def("is_fitted", &Scaler::isFitted)
        .def("feature_count", &Scaler::featureCount)
        .def_prop_ro("mean", &Scaler::mean)
        .def_prop_ro("stddev", &Scaler::stddev)
        .def("set_parameters", &Scaler::setParameters);

    nb::class_<Loss>(m, "Loss");
    nb::class_<MSELoss, Loss>(m, "MSELoss").def(nb::init<>());

    nb::class_<Model>(m, "Model");
    nb::class_<Network, Model>(m, "Network")
        .def(nb::init<const NetworkConfig&, unsigned>(),
             nb::arg("config"), nb::arg("seed") = 42)
        .def("forward", &Network::forward)
        .def("backward", &Network::backward)
        .def("update_weights", &Network::updateWeights)
        .def("predict", &Network::predict)
        .def("get_config", &Network::getConfig, nb::rv_policy::reference_internal)
        .def("num_layers", &Network::numLayers);

    nb::class_<Trainer>(m, "Trainer")
        .def(nb::init<Model&, const Loss&, const Hyperparameters&>(),
             nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
        .def("train", &Trainer::train);

    nb::class_<Evaluator>(m, "Evaluator")
        .def(nb::init<>())
        .def("evaluate", &Evaluator::evaluate)
        .def("accuracy", &Evaluator::accuracy,
             nb::arg("model"), nb::arg("data"), nb::arg("threshold") = 0.5);

    nb::class_<LoadedModel>(m, "LoadedModel")
        .def_ro("network", &LoadedModel::network)
        .def_ro("scaler", &LoadedModel::scaler);

    nb::class_<ModelIO>(m, "ModelIO")
        .def_static("save",
                    nb::overload_cast<const Network&, const Scaler&, const std::string&>(
                        &ModelIO::save))
        .def_static("save",
                    nb::overload_cast<const Network&, const std::string&>(&ModelIO::save))
        .def_static("load", &ModelIO::load);
}
