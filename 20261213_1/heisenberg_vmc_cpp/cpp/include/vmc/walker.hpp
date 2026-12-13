#pragma once
#include "vmc/model_state.hpp"
#include "vmc/pfaffian.hpp"
#include <cstdint>
#include <vector>
namespace vmc {
class PersistentWalker {
public:
    PersistentWalker(const ModelState& model, std::vector<std::int8_t> spins);
    Complex ratio(int p,int q) const;
    bool accept(int p,int q);
    void refresh();
    Complex energy() const;
    const std::vector<std::int8_t>& spins() const { return spins_; }
    const LogPhase& logphase() const { return pf_; }
    const std::vector<int>& orbitals() const { return orb_; }
    const CMatrix& ainv() const { return Ainv_; }
    const CMatrix& green() const { return G_; }
    const std::vector<double>& jastrow_field_values() const { return h_; }
private:
    const ModelState* model_;
    std::vector<std::int8_t> spins_;
    std::vector<int> orb_;
    CMatrix Ainv_,G_;
    std::vector<double> h_;
    LogPhase pf_;
};
}
