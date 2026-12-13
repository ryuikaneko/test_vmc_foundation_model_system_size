#pragma once
#include "vmc/model_state.hpp"
#include <cstdint>
#include <utility>
#include <vector>
namespace vmc {
struct ObservableMeasurement {
    double Mz2 = 0.0;
    Complex SQ = {};
    Complex S2 = {};
};
std::vector<double> jastrow_field(const ModelState& model, const std::vector<std::int8_t>& spins);
double jastrow_delta_two_flip(const ModelState& model, const std::vector<double>& h,
                              const std::vector<std::int8_t>& spins, int p, int q);
void jastrow_accept_two_flip(const ModelState& model, std::vector<double>& h,
                             const std::vector<std::int8_t>& spins, int p, int q);
double phase_delta_two_flip(const ModelState& model, const std::vector<std::int8_t>& spins, int p, int q);
Complex extra_phase_ratio(const ModelState& model, const std::vector<std::int8_t>& spins, int p, int q);
Complex local_energy(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                     const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                     const std::vector<double>& h);
Complex pair_flip_ratio(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                        const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                        const std::vector<double>& h, int i, int j);
ObservableMeasurement observables_exact(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                                        const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                                        const std::vector<double>& h);
ObservableMeasurement observables_sampled_pairs(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                                                const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                                                const std::vector<double>& h,
                                                const std::vector<std::pair<int,int>>& pairs);
}
