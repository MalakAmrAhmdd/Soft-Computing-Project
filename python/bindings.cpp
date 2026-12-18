#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <random>

#include "Activation.h"
#include "Dataset.h"
#include "Hyperparameters.h"
#include "NetworkConfig.h"
#include "Scaler.h"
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
        .def("shuffle", [](Dataset &d, unsigned seed) {
            std::mt19937 rng(seed);
            d.shuffle(rng);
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
}
