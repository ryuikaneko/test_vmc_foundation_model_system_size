#include "vmc/model_state.hpp"
#include <stdexcept>
namespace vmc {
void ModelState::validate() const {
    if (nsite == 0 || F.rows() != 2 * nsite || F.cols() != 2 * nsite) throw std::invalid_argument("ModelState: F shape mismatch");
    if (V.size() != nsite * nsite) throw std::invalid_argument("ModelState: V shape mismatch");
    if (!order_cos.empty() && order_cos.size()!=nsite) throw std::invalid_argument("ModelState: order_cos length mismatch");
    if (!order_sin.empty() && order_sin.size()!=nsite) throw std::invalid_argument("ModelState: order_sin length mismatch");
    for (const auto& b : bonds) if (b.i < 0 || b.j < 0 || std::size_t(b.i) >= nsite || std::size_t(b.j) >= nsite) throw std::invalid_argument("ModelState: invalid bond");
    for (const auto& t : triplets) if (t.a < 0 || t.b < 0 || t.c < 0 || std::size_t(t.a) >= nsite || std::size_t(t.b) >= nsite || std::size_t(t.c) >= nsite) throw std::invalid_argument("ModelState: invalid triplet");
}
}
