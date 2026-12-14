#include "ModelIO.h"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
const char* MAGIC = "NNMODEL";
const int VERSION = 1;

// ---------- writing helpers ----------
void writeValues(std::ostream& f, const Vector& v) {
    for (double x : v) {
        if (!std::isfinite(x)) throw std::runtime_error("Cannot save: model contains NaN or infinity");
        f << " " << x;
    }
    f << "\n";
}

// ---------- reading helpers ----------
[[noreturn]] void corrupt(const std::string& path, const std::string& why) {
    throw std::runtime_error("Invalid model file '" + path + "': " + why);
}

void expectLabel(std::istream& f, const std::string& label, const std::string& path) {
    std::string token;
    f >> token;
    if (!f || token != label) corrupt(path, "expected '" + label + "'");
}

template <typename T>
T readOne(std::istream& f, const std::string& path) {
    T value{};
    f >> value;
    if (!f) corrupt(path, "file is truncated or contains an invalid value");
    return value;
}

Vector readValues(std::istream& f, size_t count, const std::string& path) {
    Vector v(count);
    for (double& x : v) x = readOne<double>(f, path);
    return v;
}
}  // namespace

void ModelIO::save(const Network& network, const std::string& path) {
    save(network, Scaler(), path);
}

void ModelIO::save(const Network& network, const Scaler& scaler, const std::string& path) {
    if (scaler.isFitted() && scaler.featureCount() != network.getConfig().inputSize())
        throw std::invalid_argument("Scaler feature count does not match the network's input size");

    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot open file for writing: " + path);
    f << std::setprecision(std::numeric_limits<double>::max_digits10);   // doubles round-trip exactly

    const NetworkConfig& cfg = network.getConfig();
    f << MAGIC << " " << VERSION << "\n";
    f << "sizes " << cfg.layerSizes.size();
    for (int s : cfg.layerSizes) f << " " << s;
    f << "\nactivations";
    for (const auto& name : cfg.activationNames) f << " " << name;
    f << "\n";

    if (scaler.isFitted()) {
        f << "scaler " << scaler.featureCount() << "\nmean";
        writeValues(f, scaler.mean());
        f << "stddev";
        writeValues(f, scaler.stddev());
    } else {
        f << "scaler 0\n";
    }

    for (size_t l = 0; l < network.numLayers(); ++l) {
        f << "weights\n";
        for (const Vector& row : network.layer(l).weights()) {
            f << " ";
            writeValues(f, row);
        }
        f << "biases";
        writeValues(f, network.layer(l).biases());
    }
    f.flush();
    if (!f) throw std::runtime_error("Error while writing: " + path);
}

LoadedModel ModelIO::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open file for reading: " + path);

    // ----- header -----
    expectLabel(f, MAGIC, path);
    if (readOne<int>(f, path) != VERSION) corrupt(path, "unsupported file version");

    // ----- architecture -----
    expectLabel(f, "sizes", path);
    const size_t count = readOne<size_t>(f, path);
    if (count < 2 || count > 1000) corrupt(path, "unreasonable number of layers");
    std::vector<int> sizes(count);
    for (int& s : sizes) {
        s = readOne<int>(f, path);
        if (s < 1 || s > 1000000) corrupt(path, "unreasonable layer size");
    }
    expectLabel(f, "activations", path);
    std::vector<std::string> names(count - 1);
    for (auto& n : names) n = readOne<std::string>(f, path);

    // The constructor validates the config and rejects unknown activation names.
    Network network(NetworkConfig{sizes, names});

    // ----- scaler -----
    Scaler scaler;
    expectLabel(f, "scaler", path);
    const int features = readOne<int>(f, path);
    if (features != 0) {
        if (features != sizes.front()) corrupt(path, "scaler feature count does not match the network input size");
        expectLabel(f, "mean", path);
        Vector mean = readValues(f, features, path);
        expectLabel(f, "stddev", path);
        Vector stddev = readValues(f, features, path);
        scaler.setParameters(std::move(mean), std::move(stddev));
    }

    // ----- weights and biases: overwrite the random initial values -----
    for (size_t l = 0; l < network.numLayers(); ++l) {
        expectLabel(f, "weights", path);
        for (Vector& row : network.layer(l).weights()) row = readValues(f, row.size(), path);
        expectLabel(f, "biases", path);
        network.layer(l).biases() = readValues(f, network.layer(l).biases().size(), path);
    }

    f >> std::ws;
    if (!f.eof()) corrupt(path, "unexpected data after the last layer");

    return LoadedModel{std::move(network), std::move(scaler)};
}
