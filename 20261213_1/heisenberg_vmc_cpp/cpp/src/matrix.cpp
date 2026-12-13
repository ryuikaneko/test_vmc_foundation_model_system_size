#include "vmc/matrix.hpp"
#include <limits>

namespace vmc {
CMatrix identity(std::size_t n) {
    CMatrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) out(i, i) = 1.0;
    return out;
}

CMatrix inverse(const CMatrix& a, double pivot_tol) {
    if (a.rows() != a.cols()) throw std::invalid_argument("inverse requires square matrix");
    const std::size_t n = a.rows();
    CMatrix left = a;
    CMatrix right = identity(n);
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        double best = std::abs(left(col, col));
        for (std::size_t r = col + 1; r < n; ++r) {
            const double v = std::abs(left(r, col));
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > pivot_tol) || !std::isfinite(best)) throw std::runtime_error("singular matrix in inverse");
        if (piv != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(left(col, j), left(piv, j));
                std::swap(right(col, j), right(piv, j));
            }
        }
        const Complex d = left(col, col);
        for (std::size_t j = 0; j < n; ++j) { left(col, j) /= d; right(col, j) /= d; }
        for (std::size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const Complex f = left(r, col);
            if (std::abs(f) == 0.0) continue;
            for (std::size_t j = 0; j < n; ++j) {
                left(r, j) -= f * left(col, j);
                right(r, j) -= f * right(col, j);
            }
        }
    }
    return right;
}

CMatrix multiply(const CMatrix& a, const CMatrix& b) {
    if (a.cols() != b.rows()) throw std::invalid_argument("multiply dimension mismatch");
    CMatrix out(a.rows(), b.cols());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const Complex aik = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j) out(i, j) += aik * b(k, j);
        }
    return out;
}

double max_abs_diff(const CMatrix& a, const CMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) throw std::invalid_argument("max_abs_diff dimension mismatch");
    double out = 0.0;
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < a.cols(); ++j) out = std::max(out, std::abs(a(i, j) - b(i, j)));
    return out;
}
}
