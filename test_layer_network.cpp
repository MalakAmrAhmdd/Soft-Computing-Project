// Tests for Layer, Model and Network.
// Build: g++ -std=c++17 -Wall -Wextra -Iinc src/*.cpp test_layer_network.cpp -o test_ln
#include <algorithm>
#include <cmath>
#include <iostream>
#include "Layer.h"
#include "Loss.h"
#include "Network.h"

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

// Gives a 2-in / 2-out layer known weights so results can be calculated by hand.
static Layer makeKnownLayer(const char* actName) {
    std::mt19937 rng(1);
    Layer l(2, 2, ActivationFactory::create(actName), rng);
    l.weights() = {{0.5, -0.5}, {1.0, 2.0}};
    l.biases() = {0.1, -0.2};
    return l;
}

int main() {
    // ================= Layer =================
    {
        std::mt19937 rng(3);
        Layer l(4, 3, ActivationFactory::create("sigmoid"), rng);
        const double limit = std::sqrt(6.0 / 7.0);
        bool inRange = true;
        for (const auto& row : l.weights())
            for (double w : row) if (std::abs(w) > limit) inRange = false;
        bool zeroBias = std::all_of(l.biases().begin(), l.biases().end(), [](double v) { return v == 0.0; });
        CHECK(l.weights().size() == 3 && l.weights()[0].size() == 4, "weights are [output][input]");
        CHECK(inRange && zeroBias, "Xavier range respected, biases start at zero");
        CHECK(throws([&] { Layer bad(0, 3, ActivationFactory::create("tanh"), rng); }), "zero-size layer rejected");
    }
    {
        // Forward by hand, linear activation: z0 = 0.5*1 - 0.5*2 + 0.1 = -0.4 ; z1 = 1*1 + 2*2 - 0.2 = 4.8
        Layer l = makeKnownLayer("linear");
        Vector out = l.forward({1.0, 2.0});
        CHECK(close(out[0], -0.4) && close(out[1], 4.8), "forward by hand (linear)");

        Layer t = makeKnownLayer("tanh");
        Vector ot = t.forward({1.0, 2.0});
        CHECK(close(ot[0], std::tanh(-0.4)) && close(ot[1], std::tanh(4.8)), "forward by hand (tanh)");
        CHECK(throws([&] { l.forward({1.0}); }), "forward rejects wrong input size");
    }
    {
        // Backward by hand, linear (f' = 1), gradOutput = {1, 0.5}
        Layer l = makeKnownLayer("linear");
        l.forward({1.0, 2.0});
        Vector gin = l.backward({1.0, 0.5});
        // dL/db = {1, 0.5};  dL/dW = delta_j * x_i = {{1,2},{0.5,1}};  dL/dx_i = sum_j W_ji*delta_j = {1.0, 0.5}
        CHECK(close(l.gradBiases()[0], 1.0) && close(l.gradBiases()[1], 0.5), "backward: bias gradients");
        CHECK(close(l.gradWeights()[0][0], 1.0) && close(l.gradWeights()[0][1], 2.0) &&
              close(l.gradWeights()[1][0], 0.5) && close(l.gradWeights()[1][1], 1.0), "backward: weight gradients");
        CHECK(close(gin[0], 1.0) && close(gin[1], 0.5), "backward: gradient passed to previous layer");

        // Gradients accumulate over a batch: a second identical sample doubles them.
        l.forward({1.0, 2.0});
        l.backward({1.0, 0.5});
        CHECK(close(l.gradWeights()[0][1], 4.0), "gradients accumulate over samples");

        // Update with the batch average: 2 samples -> avg dW[0][1] = 2.0, so W = -0.5 - 0.1*2.0 = -0.7
        l.applyGradients(0.1, 2);
        CHECK(close(l.weights()[0][1], -0.7) && close(l.biases()[0], 0.1 - 0.1 * 1.0), "update uses the batch average");
        CHECK(close(l.gradWeights()[0][1], 0.0) && close(l.gradBiases()[1], 0.0), "gradients cleared after the update");
    }
    {
        std::mt19937 rng(1);
        Layer l(2, 2, ActivationFactory::create("tanh"), rng);
        CHECK(throws([&] { l.backward({1.0, 1.0}); }), "backward before forward throws");
    }

    // ================= Network =================
    {
        NetworkConfig cfg{{3, 5, 4, 2}, {"tanh", "RELU", "sigmoid"}};
        Network net(cfg, 11);
        CHECK(net.numLayers() == 3, "network has one layer per layer transition");
        CHECK(net.layer(0).inputSize() == 3 && net.layer(0).outputSize() == 5 &&
              net.layer(2).inputSize() == 4 && net.layer(2).outputSize() == 2, "layer shapes follow the config");
        CHECK(net.getConfig().activationNames[1] == "relu", "activation names stored in canonical form");
        Vector out = net.predict({0.1, 0.2, 0.3});
        CHECK(out.size() == 2, "predict returns the output layer size");
        CHECK(out[0] > 0.0 && out[0] < 1.0, "sigmoid output stays in (0,1)");

        Network same(cfg, 11), other(cfg, 12);
        CHECK(same.predict({0.1, 0.2, 0.3}) == out, "same seed gives identical network");
        CHECK(other.predict({0.1, 0.2, 0.3}) != out, "different seed gives a different network");

        CHECK(throws([&] { net.predict({1.0, 2.0}); }), "wrong input size throws");
        CHECK(throws([] { Network n(NetworkConfig{{3}, {}}); }), "invalid config rejected");
        CHECK(throws([] { Network n(NetworkConfig{{3, 2}, {"banana"}}); }), "unknown activation rejected");

        Model& asModel = net;                              // used polymorphically, as Trainer will
        CHECK(asModel.forward({0.1, 0.2, 0.3}) == out, "works through the Model interface");
    }

    // ===== The key test: backprop gradients vs numerical gradients =====
    {
        NetworkConfig cfg{{3, 4, 3, 2}, {"tanh", "sigmoid", "linear"}};
        Network net(cfg, 5);
        MSELoss mse;
        Vector x{0.5, -0.3, 0.8}, y{1.0, 0.0};

        Vector out = net.forward(x);
        net.backward(mse.gradient(out, y));                 // one forward + one backward = one sample

        // Copy the analytic gradients before the numerical loop re-runs forward passes
        std::vector<Matrix> analyticW;
        std::vector<Vector> analyticB;
        for (size_t l = 0; l < net.numLayers(); ++l) {
            analyticW.push_back(net.layer(l).gradWeights());
            analyticB.push_back(net.layer(l).gradBiases());
        }

        auto lossNow = [&] { return mse.value(net.forward(x), y); };
        const double h = 1e-6;
        double worst = 0.0;
        int checked = 0;
        for (size_t l = 0; l < net.numLayers(); ++l) {
            auto& W = net.layer(l).weights();
            for (size_t j = 0; j < W.size(); ++j) {
                for (size_t i = 0; i < W[j].size(); ++i) {
                    double orig = W[j][i];
                    W[j][i] = orig + h; double up = lossNow();
                    W[j][i] = orig - h; double dn = lossNow();
                    W[j][i] = orig;
                    worst = std::max(worst, std::abs(analyticW[l][j][i] - (up - dn) / (2 * h)));
                    ++checked;
                }
            }
            auto& B = net.layer(l).biases();
            for (size_t j = 0; j < B.size(); ++j) {
                double orig = B[j];
                B[j] = orig + h; double up = lossNow();
                B[j] = orig - h; double dn = lossNow();
                B[j] = orig;
                worst = std::max(worst, std::abs(analyticB[l][j] - (up - dn) / (2 * h)));
                ++checked;
            }
        }
        std::cout << "  gradient check: " << checked << " parameters, worst difference " << worst << "\n";
        CHECK(worst < 1e-7, "backprop gradients match numerical gradients for every weight and bias");
    }

    // One small gradient step on a sample must reduce its loss.
    {
        Network net(NetworkConfig{{2, 3, 1}, {"tanh", "sigmoid"}}, 9);
        MSELoss mse;
        Vector x{1.0, 0.0}, y{1.0};
        double before = mse.value(net.forward(x), y);
        net.backward(mse.gradient(net.forward(x), y));
        net.updateWeights(0.1, 1);
        double after = mse.value(net.forward(x), y);
        CHECK(after < before, "one gradient step reduces the loss");
    }

    std::cout << (failures == 0 ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return failures == 0 ? 0 : 1;
}
