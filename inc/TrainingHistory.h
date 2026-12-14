#pragma once
#include <stdexcept>
#include <vector>

// Records the average loss of every epoch.
class TrainingHistory {
public:
    void add(double loss) { losses.push_back(loss); }
    size_t epochs() const { return losses.size(); }
    const std::vector<double>& epochLosses() const { return losses; }
    double finalLoss() const {
        if (losses.empty()) throw std::runtime_error("No epochs recorded yet");
        return losses.back();
    }

private:
    std::vector<double> losses;
};
