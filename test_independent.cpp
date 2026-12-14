// Tests for the classes that depend on no other class of ours.
#include <cmath>
#include <iostream>
#include <string>
#include "./inc/Activation.h"
#include "./inc/Dataset.h"
#include "./inc/Hyperparameters.h"
#include "./inc/Loss.h"
#include "./inc/NetworkConfig.h"
#include "./inc/TrainingHistory.h"

static int failures = 0;
#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (cond) std::cout << "[PASS] " << msg << "\n";              \
        else { std::cout << "[FAIL] " << msg << "\n"; ++failures; }   \
    } while (0)

static bool close(double a, double b, double tol = 1e-6) { return std::abs(a - b) < tol; }

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    // ---- Activation ----
    auto sig = ActivationFactory::create("sigmoid");
    auto th = ActivationFactory::create("tanh");
    auto re = ActivationFactory::create("relu");
    auto li = ActivationFactory::create("linear");
    CHECK(close(sig.apply(0.0), 0.5), "sigmoid(0) = 0.5");
    CHECK(close(sig.derivative(sig.apply(0.0)), 0.25), "sigmoid'(0) = 0.25");
    CHECK(close(th.apply(0.0), 0.0) && close(th.derivative(th.apply(0.0)), 1.0), "tanh(0) = 0, tanh'(0) = 1");
    CHECK(re.apply(-2.0) == 0.0 && re.apply(3.0) == 3.0, "relu clips negatives");
    CHECK(li.apply(-1.5) == -1.5 && li.derivative(7.0) == 1.0, "linear is identity");

    // Derivative (written in terms of output) must match a numerical derivative.
    bool derivOk = true;
    for (const auto& name : ActivationFactory::availableNames()) {
        Activation a = ActivationFactory::create(name);
        for (double z : {-2.0, -0.7, 0.4, 1.3}) {           // avoids relu's kink at 0
            const double h = 1e-6;
            double numeric = (a.apply(z + h) - a.apply(z - h)) / (2 * h);
            if (!close(a.derivative(a.apply(z)), numeric, 1e-5)) derivOk = false;
        }
    }
    CHECK(derivOk, "every derivative matches a numerical derivative");
    CHECK(ActivationFactory::create("TANH").getName() == "tanh", "factory is case-insensitive");
    CHECK(throws([] { ActivationFactory::create("banana"); }), "unknown activation throws");
    CHECK(ActivationFactory::exists("relu") && !ActivationFactory::exists("banana"), "exists() works");

    // ---- NetworkConfig ----
    NetworkConfig cfg{{8, 6, 1}, {"tanh", "sigmoid"}};
    CHECK(!throws([&] { cfg.validate(); }), "valid config passes");
    CHECK(cfg.inputSize() == 8 && cfg.outputSize() == 1 && cfg.numLayers() == 2, "config accessors");
    CHECK(throws([] { NetworkConfig{{8}, {}}.validate(); }), "single layer rejected");
    CHECK(throws([] { NetworkConfig{{8, 0, 1}, {"tanh", "tanh"}}.validate(); }), "zero-size layer rejected");
    CHECK(throws([] { NetworkConfig{{8, 6, 1}, {"tanh"}}.validate(); }), "wrong number of activations rejected");

    // ---- Hyperparameters ----
    Hyperparameters hp;
    CHECK(!throws([&] { hp.validate(); }), "default hyperparameters are valid");
    Hyperparameters bad = hp;
    bad.batchSize = 0;
    CHECK(throws([&] { bad.validate(); }), "batchSize 0 rejected");
    bad = hp;
    bad.learningRate = -1;
    CHECK(throws([&] { bad.validate(); }), "negative learning rate rejected");

    // ---- Loss ----
    MSELoss mse;
    Vector pred{0.3, 0.8}, target{1.0, 0.0};
    CHECK(close(mse.value(pred, target), 0.565), "MSE value by hand = 0.565");
    Vector g = mse.gradient(pred, target);
    CHECK(close(g[0], -0.7) && close(g[1], 0.8), "MSE gradient by hand = {-0.7, 0.8}");
    bool gradOk = true;                                    // compare with finite differences
    for (size_t j = 0; j < pred.size(); ++j) {
        Vector up = pred, dn = pred;
        up[j] += 1e-6;
        dn[j] -= 1e-6;
        double numeric = (mse.value(up, target) - mse.value(dn, target)) / 2e-6;
        if (!close(g[j], numeric, 1e-5)) gradOk = false;
    }
    CHECK(gradOk, "MSE gradient matches numerical gradient");
    CHECK(throws([&] { mse.value({1.0}, {1.0, 2.0}); }), "size mismatch throws");
    const Loss& base = mse;                                // used polymorphically, as Trainer will
    CHECK(close(base.value(pred, target), 0.565), "works through the Loss interface");

    // ---- Dataset ----
    Matrix X{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}, {3, 3}};
    Matrix Y{{0}, {1}, {1}, {0}, {4}, {6}};
    Dataset ds(X, Y);
    CHECK(ds.size() == 6 && ds.inputSize() == 2 && ds.outputSize() == 1, "dataset shape");
    CHECK(throws([] { Dataset(Matrix{{1}}, Matrix{}); }), "mismatched X/Y rejected");
    CHECK(throws([] { Dataset(Matrix{{1}, {1, 2}}, Matrix{{1}, {1}}); }), "ragged rows rejected");
    std::mt19937 rng(7);
    ds.shuffle(rng);
    bool paired = true;                                    // each target must still match its input
    for (size_t i = 0; i < ds.size(); ++i) {
        double expected = (ds.input(i)[0] == 0 && ds.input(i)[1] == 0) ? 0
                        : (ds.input(i)[0] + ds.input(i)[1] == 1)       ? 1
                        : (ds.input(i)[0] == 1 && ds.input(i)[1] == 1) ? 0
                        : ds.input(i)[0] * 2;
        if (ds.target(i)[0] != expected) paired = false;
    }
    CHECK(paired && ds.size() == 6, "shuffle keeps inputs and targets paired");
    auto parts = ds.split(0.5);
    CHECK(parts.first.size() == 3 && parts.second.size() == 3, "split 50/50");
    CHECK(throws([&] { ds.split(1.0); }), "invalid split ratio rejected");

    // ---- TrainingHistory ----
    TrainingHistory h;
    CHECK(throws([&] { h.finalLoss(); }), "finalLoss on empty history throws");
    h.add(0.5);
    h.add(0.25);
    CHECK(h.epochs() == 2 && close(h.finalLoss(), 0.25), "history records losses");

    std::cout << (failures == 0 ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return failures == 0 ? 0 : 1;
}
