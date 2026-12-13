#pragma once
#include "vmc/walker.hpp"
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
namespace vmc {
struct SamplerOptions { double global_proposal_probability=0.2; std::size_t refresh_every_accepted=24; };
class Sampler {
public:
    Sampler(const ModelState& model, PersistentWalker walker, std::uint64_t seed, SamplerOptions options={});
    bool proposal();
    void sweep();
    void sweeps(std::size_t count);
    Complex sample_energy_after_stride(std::size_t stride_sweeps);
    double acceptance() const { return proposals_?double(accepted_)/double(proposals_):0.0; }
    std::uint64_t proposals() const { return proposals_; }
    std::uint64_t accepted() const { return accepted_; }
    PersistentWalker& walker(){return walker_;}
private:
    std::pair<int,int> choose_pair();
    const ModelState* model_; PersistentWalker walker_; std::mt19937_64 rng_; SamplerOptions options_;
    std::uint64_t proposals_=0,accepted_=0,accepted_since_refresh_=0;
};
}
