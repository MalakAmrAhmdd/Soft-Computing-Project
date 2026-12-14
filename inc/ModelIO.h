#pragma once
#include <string>
#include "Network.h"
#include "Scaler.h"

// What load() returns: the network together with the scaler it was trained with.
struct LoadedModel {
    Network network;
    Scaler scaler;      // not fitted if the model was saved without scaling
};

// Saves and loads a trained model in ONE plain-text file.
// The network and its scaler travel together, so a loaded model cannot be
// paired with the wrong scaling by mistake.
//
// File layout (labels make it readable and let load() detect corruption):
//   NNMODEL 1
//   sizes <count> <layer sizes...>
//   activations <names...>
//   scaler 0                         (no scaling)
//     or
//   scaler <features> / mean <...> / stddev <...>
//   then, for every layer:   weights <rows of the matrix...>   biases <values...>
class ModelIO {
public:
    static void save(const Network& network, const Scaler& scaler, const std::string& path);
    static void save(const Network& network, const std::string& path);   // no scaling
    static LoadedModel load(const std::string& path);
};
