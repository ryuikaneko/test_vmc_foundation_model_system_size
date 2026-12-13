#pragma once
#include "vmc/matrix.hpp"
#include <cstdint>
#include <vector>

namespace vmc {
struct Bond { int i = 0, j = 0; double coupling = 1.0; };
struct Triplet { int a = 0, b = 0, c = 0, gamma = 0; };

struct ModelState {
    std::size_t nsite = 0;
    CMatrix F;
    std::vector<double> V; // row-major nsite x nsite
    std::vector<Bond> bonds;
    std::vector<double> order_cos;
    std::vector<double> order_sin;
    double mz2_scale = 1.0;
    double beta = 0.0;
    std::vector<Triplet> triplets;

    double v(std::size_t i, std::size_t j) const { return V.at(i * nsite + j); }
    void validate() const;
};
}
