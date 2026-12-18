#include <nanobind/nanobind.h>

namespace nb = nanobind;

NB_MODULE(soft_project, m) {
    m.doc() = "soft_project neural-network bindings";
}
