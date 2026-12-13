#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vmc {
using Complex = std::complex<double>;

class CMatrix {
public:
    CMatrix() = default;
    CMatrix(std::size_t rows, std::size_t cols, Complex value = {})
        : rows_(rows), cols_(cols), data_(rows * cols, value) {}
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    Complex& operator()(std::size_t i, std::size_t j) { return data_.at(i * cols_ + j); }
    const Complex& operator()(std::size_t i, std::size_t j) const { return data_.at(i * cols_ + j); }
    const std::vector<Complex>& data() const { return data_; }
    std::vector<Complex>& data() { return data_; }
private:
    std::size_t rows_ = 0, cols_ = 0;
    std::vector<Complex> data_;
};

CMatrix identity(std::size_t n);
CMatrix inverse(const CMatrix& a, double pivot_tol = 1e-14);
CMatrix multiply(const CMatrix& a, const CMatrix& b);
double max_abs_diff(const CMatrix& a, const CMatrix& b);
}
