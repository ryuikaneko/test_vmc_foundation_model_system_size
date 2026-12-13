#pragma once
#include "vmc/matrix.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace vmc {
struct LogPhase { double logabs = -INFINITY; Complex phase = {}; };
struct RefreshState { LogPhase pf; CMatrix Ainv; CMatrix G; std::vector<int> orb; };

LogPhase pfaffian_logphase(const CMatrix& ain, double pivot_tol = 1e-14);
std::vector<int> init_orbitals(const std::vector<std::int8_t>& spins);
CMatrix build_selected_matrix(const CMatrix& F, const std::vector<int>& orb);
CMatrix build_G(const CMatrix& Ainv, const CMatrix& F, const std::vector<int>& orb);
RefreshState refresh_log_state(const CMatrix& F, const std::vector<std::int8_t>& spins);
int new_orbital_for_flipped_spin(int site, std::int8_t old_spin);
Complex pf_ratio_two_spin_flip(const CMatrix& F, const CMatrix& Ainv, const CMatrix& G,
                               const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                               int p, int q);
Complex accept_two_spin_flip(const CMatrix& F, CMatrix& Ainv, CMatrix& G, std::vector<int>& orb,
                             const std::vector<std::int8_t>& spins, int p, int q);
LogPhase update_log_state(LogPhase state, Complex ratio);
Complex log_derivative_dF(const CMatrix& Ainv, const std::vector<int>& orb, const CMatrix& dF);
}
