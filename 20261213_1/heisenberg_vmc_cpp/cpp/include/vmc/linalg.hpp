#pragma once
#include "vmc/matrix.hpp"
#include <vector>

namespace vmc {
struct HermitianEigenResult {
    std::vector<double> eigenvalues;
    CMatrix eigenvectors; // columns are eigenvectors, ascending eigenvalues
};

HermitianEigenResult hermitian_eigh(const CMatrix& a);
CMatrix least_squares_solve(const CMatrix& a, const CMatrix& b, double rcond=1e-11);
}
