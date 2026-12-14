// Tests for Scaler and ModelIO.
// Build: g++ -std=c++17 -Wall -Wextra -Iinc src/*.cpp test_scaler_modelio.cpp -o test_sm
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include "Evaluator.h"
#include "ModelIO.h"
#include "Network.h"
#include "Scaler.h"
#include "Trainer.h"

static int failures = 0;
#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (cond) std::cout << "[PASS] " << msg << "\n";              \
        else { std::cout << "[FAIL] " << msg << "\n"; ++failures; }   \
    } while (0)

static bool close(double a, double b, double tol = 1e-9) { return std::abs(a - b) < tol; }

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static std::string readFile(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
static void writeFile(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    f << text;
}
static std::string replaceFirst(std::string s, const std::string& from, const std::string& to) {
    size_t pos = s.find(from);
    if (pos != std::string::npos) s.replace(pos, from.size(), to);
    return s;
}

int main() {
    const std::string file = "test_model.txt";

    // ================= Scaler =================
    {
        Dataset d({{1, 10}, {3, 10}, {5, 10}}, {{0}, {1}, {0}});
        Scaler s;
        CHECK(!s.isFitted(), "a new scaler is not fitted");
        CHECK(throws([&] { s.transform({1, 10}); }), "transform before fit throws");
        s.fit(d);
        CHECK(s.isFitted() && s.featureCount() == 2, "fit learns one mean/stddev per feature");
        CHECK(close(s.mean()[0], 3.0) && close(s.mean()[1], 10.0), "means by hand = {3, 10}");
        CHECK(close(s.stddev()[0], std::sqrt(8.0 / 3.0)), "stddev by hand = sqrt(8/3)");
        CHECK(close(s.stddev()[1], 1.0), "constant feature gets stddev 1 (no division by zero)");
        Vector t = s.transform({5, 10});
        CHECK(close(t[0], 2.0 / std::sqrt(8.0 / 3.0)) && close(t[1], 0.0), "transform by hand");
        CHECK(throws([&] { s.transform({1, 2, 3}); }), "wrong input size throws");

        Dataset scaled = s.transformDataset(d);
        CHECK(scaled.target(1)[0] == 1.0 && scaled.size() == 3, "targets are left unchanged");

        Dataset big({{100}, {110}, {120}, {130}, {140}}, {{0}, {0}, {0}, {1}, {1}});
        Scaler s2;
        s2.fit(big);
        Dataset sb = s2.transformDataset(big);
        double mean = 0, var = 0;
        for (size_t i = 0; i < sb.size(); ++i) mean += sb.input(i)[0];
        mean /= sb.size();
        for (size_t i = 0; i < sb.size(); ++i) var += (sb.input(i)[0] - mean) * (sb.input(i)[0] - mean);
        var /= sb.size();
        CHECK(close(mean, 0.0) && close(var, 1.0), "scaled training data has mean 0 and variance 1");

        CHECK(throws([] { Scaler x; x.setParameters({1.0}, {0.0}); }), "setParameters rejects stddev 0");
        CHECK(throws([] { Scaler x; x.setParameters({1.0, 2.0}, {1.0}); }), "setParameters rejects mismatched lengths");
    }

    // ================= ModelIO: round trip =================
    {
        Network net(NetworkConfig{{3, 5, 2}, {"tanh", "sigmoid"}}, 5);
        Dataset d({{1, 20, 300}, {2, 10, 100}, {3, 30, 200}, {4, 40, 500}}, {{1, 0}, {0, 1}, {1, 0}, {0, 1}});
        Scaler sc;
        sc.fit(d);
        ModelIO::save(net, sc, file);
        LoadedModel loaded = ModelIO::load(file);

        bool sameWeights = true;
        for (size_t l = 0; l < net.numLayers(); ++l) {
            if (net.layer(l).weights() != loaded.network.layer(l).weights()) sameWeights = false;
            if (net.layer(l).biases() != loaded.network.layer(l).biases()) sameWeights = false;
        }
        CHECK(sameWeights, "every weight and bias round-trips EXACTLY");
        CHECK(loaded.network.getConfig().layerSizes == net.getConfig().layerSizes &&
              loaded.network.getConfig().activationNames == net.getConfig().activationNames, "architecture round-trips");
        CHECK(loaded.scaler.isFitted() && loaded.scaler.mean() == sc.mean() && loaded.scaler.stddev() == sc.stddev(),
              "scaler round-trips EXACTLY (stored in the same file)");

        Vector raw{2.5, 25.0, 250.0};
        CHECK(loaded.network.predict(loaded.scaler.transform(raw)) == net.predict(sc.transform(raw)),
              "loaded scaler + network give identical predictions to the original pair");
    }

    // ================= ModelIO: model without a scaler =================
    {
        Network net(NetworkConfig{{2, 3, 1}, {"relu", "linear"}}, 8);
        ModelIO::save(net, file);
        LoadedModel loaded = ModelIO::load(file);
        CHECK(!loaded.scaler.isFitted(), "model saved without scaler loads with no scaler");
        CHECK(loaded.network.predict({0.3, -0.4}) == net.predict({0.3, -0.4}), "predictions identical");
    }

    // ================= End to end: train -> save -> load -> predict =================
    {
        Dataset raw({{100}, {110}, {120}, {130}, {140}, {150}, {160}, {170}, {180}, {190}},
                    {{0}, {0}, {0}, {0}, {0}, {1}, {1}, {1}, {1}, {1}});
        Scaler sc;
        sc.fit(raw);
        Dataset scaled = sc.transformDataset(raw);

        Hyperparameters hp;
        hp.learningRate = 0.5;
        hp.epochs = 3000;
        hp.batchSize = 2;
        hp.seed = 3;
        Network net(NetworkConfig{{1, 3, 1}, {"tanh", "sigmoid"}}, 3);
        MSELoss mse;
        Trainer(net, mse, hp).train(scaled);
        Evaluator ev;
        double accBefore = ev.accuracy(net, scaled);

        ModelIO::save(net, sc, file);
        LoadedModel m = ModelIO::load(file);
        // New data arrives in RAW units; the loaded model scales it itself.
        Dataset rawScaledByLoaded = m.scaler.transformDataset(raw);
        double accAfter = ev.accuracy(m.network, rawScaledByLoaded);
        std::cout << "  accuracy before saving " << accBefore << ", after loading " << accAfter << "\n";
        CHECK(accBefore >= 0.9, "end to end: trained model is accurate");
        CHECK(accAfter == accBefore, "end to end: loaded model has the same accuracy");
        CHECK(m.network.predict(m.scaler.transform({185.0}))[0] > 0.5 &&
              m.network.predict(m.scaler.transform({105.0}))[0] < 0.5, "end to end: predicts new raw values correctly");
    }

    // ================= ModelIO: errors =================
    {
        Network net(NetworkConfig{{1, 2, 1}, {"tanh", "sigmoid"}}, 2);
        Scaler sc;
        sc.setParameters({5.0}, {2.0});
        ModelIO::save(net, sc, file);
        const std::string good = readFile(file);

        CHECK(throws([] { ModelIO::load("does_not_exist.txt"); }), "missing file throws");

        writeFile(file, replaceFirst(good, "NNMODEL", "XXMODEL"));
        CHECK(throws([&] { ModelIO::load(file); }), "wrong header throws");

        writeFile(file, replaceFirst(good, "NNMODEL 1", "NNMODEL 2"));
        CHECK(throws([&] { ModelIO::load(file); }), "unsupported version throws");

        writeFile(file, good.substr(0, good.size() / 2));
        CHECK(throws([&] { ModelIO::load(file); }), "truncated file throws");

        writeFile(file, good + " 1.5");
        CHECK(throws([&] { ModelIO::load(file); }), "extra data at the end throws");

        writeFile(file, replaceFirst(good, "tanh", "banana"));
        CHECK(throws([&] { ModelIO::load(file); }), "unknown activation in file throws");

        writeFile(file, replaceFirst(good, "scaler 1", "scaler 2"));
        CHECK(throws([&] { ModelIO::load(file); }), "scaler/network size mismatch in file throws");

        Scaler wrong;
        wrong.setParameters({1.0, 2.0}, {1.0, 1.0});
        CHECK(throws([&] { ModelIO::save(net, wrong, file); }), "saving a scaler that does not fit the network throws");

        CHECK(throws([&] { ModelIO::save(net, "no_such_folder/model.txt"); }), "saving to an unwritable path throws");

        net.layer(0).weights()[0][0] = std::nan("");
        CHECK(throws([&] { ModelIO::save(net, file); }), "saving NaN weights throws");
    }

    std::remove(file.c_str());
    std::cout << (failures == 0 ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return failures == 0 ? 0 : 1;
}
