// Tests for Trainer and Evaluator.
// Build: g++ -std=c++17 -Wall -Wextra -Iinc src/*.cpp test_trainer_evaluator.cpp -o test_te
#include <cmath>
#include <iostream>
#include "Dataset.h"
#include "Evaluator.h"
#include "Loss.h"
#include "Network.h"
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

// A fake model that only counts calls: proves Trainer's loop structure, and that
// Trainer works with ANY Model, not just Network.
class MockModel : public Model {
public:
    int forwards = 0, backwards = 0, updates = 0;
    std::vector<int> batchSizes;
    Vector forward(const Vector& x) override { ++forwards; return x; }
    Vector backward(const Vector& g) override { ++backwards; return g; }
    void updateWeights(double, int batchSize) override { ++updates; batchSizes.push_back(batchSize); }
};

int main() {
    Dataset xorData({{0, 0}, {0, 1}, {1, 0}, {1, 1}}, {{0}, {1}, {1}, {0}});
    MSELoss mse;
    Evaluator ev;

    // ---------- Trainer: loop structure (mock model) ----------
    {
        MockModel mock;
        Dataset d({{1}, {2}, {3}, {4}, {5}}, {{1}, {2}, {3}, {4}, {5}});   // 5 samples
        Hyperparameters hp;
        hp.epochs = 3;
        hp.batchSize = 2;                                    // batches of 2, 2, 1 per epoch
        Trainer t(mock, mse, hp);
        TrainingHistory h = t.train(d);
        CHECK(mock.forwards == 15 && mock.backwards == 15, "every sample is forwarded and backpropagated once per epoch");
        CHECK(mock.updates == 9, "one update per batch (3 batches x 3 epochs)");
        CHECK(mock.batchSizes[0] == 2 && mock.batchSizes[2] == 1, "last batch is smaller and reports its real size");
        CHECK(h.epochs() == 3, "history has one entry per epoch");
        CHECK(close(h.finalLoss(), 0.0), "mock returns the input, so its loss is 0");
    }

    // ---------- Trainer: input validation ----------
    {
        Network net(NetworkConfig{{2, 2, 1}, {"tanh", "sigmoid"}});
        Hyperparameters bad;
        bad.epochs = 0;
        CHECK(throws([&] { Trainer t(net, mse, bad); }), "invalid hyperparameters rejected at construction");
        Dataset wrongShape({{1, 2, 3}}, {{1}});
        Trainer t(net, mse, Hyperparameters{});
        CHECK(throws([&] { t.train(wrongShape); }), "dataset that does not fit the model throws");
    }

    // ---------- Learning XOR (needs a hidden layer, so proves backprop works) ----------
    {
        Hyperparameters hp;
        hp.learningRate = 0.5;
        hp.epochs = 5000;
        hp.batchSize = 1;
        hp.seed = 42;
        Network net(NetworkConfig{{2, 4, 1}, {"tanh", "sigmoid"}}, 42);
        double before = ev.evaluate(net, mse, xorData);
        Trainer trainer(net, mse, hp);
        TrainingHistory h = trainer.train(xorData);
        double after = ev.evaluate(net, mse, xorData);
        std::cout << "  XOR loss before " << before << ", after " << after << "\n";
        CHECK(h.epochs() == 5000, "XOR: history length equals epochs");
        CHECK(h.epochLosses().front() > h.finalLoss(), "XOR: loss decreased during training");
        CHECK(after < 0.01, "XOR: final loss below 0.01");
        CHECK(ev.accuracy(net, xorData) == 1.0, "XOR: accuracy 100%");
    }

    // ---------- Mini-batch and full-batch training also learn ----------
    {
        Hyperparameters hp;
        hp.learningRate = 1.0;
        hp.epochs = 20000;
        hp.batchSize = 4;                                    // full batch
        Network net(NetworkConfig{{2, 4, 1}, {"tanh", "sigmoid"}}, 42);
        Trainer(net, mse, hp).train(xorData);
        CHECK(ev.accuracy(net, xorData) == 1.0, "XOR: full-batch training reaches 100% accuracy");
    }

    // ---------- Regression with a known answer: y = 2x + 1 ----------
    {
        Dataset line({{-1.0}, {-0.5}, {0.0}, {0.5}, {1.0}}, {{-1.0}, {0.0}, {1.0}, {2.0}, {3.0}});
        Hyperparameters hp;
        hp.learningRate = 0.1;
        hp.epochs = 1500;
        hp.batchSize = 2;                                    // 5 samples: batches 2, 2, 1
        Network net(NetworkConfig{{1, 1}, {"linear"}}, 3);
        Trainer(net, mse, hp).train(line);
        double w = net.layer(0).weights()[0][0], b = net.layer(0).biases()[0];
        std::cout << "  learned w = " << w << ", b = " << b << "  (expected 2 and 1)\n";
        CHECK(std::abs(w - 2.0) < 0.01 && std::abs(b - 1.0) < 0.01, "regression recovers y = 2x + 1");
    }

    // ---------- Reproducibility and the seed ----------
    {
        Hyperparameters hp;
        hp.learningRate = 0.5;
        hp.epochs = 300;
        hp.seed = 7;
        NetworkConfig cfg{{2, 4, 1}, {"tanh", "sigmoid"}};
        Network a(cfg, 1), b(cfg, 1), c(cfg, 1);
        Trainer(a, mse, hp).train(xorData);
        Trainer(b, mse, hp).train(xorData);
        Hyperparameters hp2 = hp;
        hp2.seed = 8;                                        // same network, different visiting order
        Trainer(c, mse, hp2).train(xorData);
        CHECK(a.predict({0, 1}) == b.predict({0, 1}), "same seed -> identical trained network");
        CHECK(a.predict({0, 1}) != c.predict({0, 1}), "different seed -> different visiting order, different result");
    }
    {
        Dataset d({{0}, {1}, {2}, {3}}, {{0}, {1}, {2}, {3}});
        Network net(NetworkConfig{{1, 1}, {"linear"}});
        Hyperparameters hp;
        hp.epochs = 5;
        Trainer(net, mse, hp).train(d);
        bool unchanged = true;
        for (size_t i = 0; i < d.size(); ++i) if (d.input(i)[0] != static_cast<double>(i)) unchanged = false;
        CHECK(unchanged, "training does not reorder the caller's dataset");
    }

    // ---------- Evaluator ----------
    {
        Network net(NetworkConfig{{2, 3, 1}, {"tanh", "sigmoid"}}, 21);
        double manual = 0.0;
        for (size_t i = 0; i < xorData.size(); ++i)
            manual += mse.value(net.predict(xorData.input(i)), xorData.target(i));
        manual /= xorData.size();
        Vector before = net.predict({1, 0});
        double e = ev.evaluate(net, mse, xorData);
        CHECK(close(e, manual), "evaluate equals the hand-computed average loss");
        CHECK(net.predict({1, 0}) == before, "evaluate does not change the model");
    }
    {
        // identity network (W = 1, b = 0) so predictions are known: pred = x
        Network id(NetworkConfig{{1, 1}, {"linear"}});
        id.layer(0).weights() = {{1.0}};
        id.layer(0).biases() = {0.0};
        Dataset d({{0.2}, {0.9}, {0.4}, {0.7}}, {{0}, {1}, {1}, {1}});
        CHECK(close(ev.accuracy(id, d), 0.75), "binary accuracy by hand = 3/4");

        Network id2(NetworkConfig{{2, 2}, {"linear"}});
        id2.layer(0).weights() = {{1.0, 0.0}, {0.0, 1.0}};
        id2.layer(0).biases() = {0.0, 0.0};
        Dataset m({{0.9, 0.1}, {0.2, 0.8}, {0.6, 0.4}}, {{1, 0}, {0, 1}, {0, 1}});
        CHECK(close(ev.accuracy(id2, m), 2.0 / 3.0), "multi-class (argmax) accuracy by hand = 2/3");
    }

    std::cout << (failures == 0 ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return failures == 0 ? 0 : 1;
}
