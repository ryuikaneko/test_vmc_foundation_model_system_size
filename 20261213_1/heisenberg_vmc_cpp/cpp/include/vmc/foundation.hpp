#pragma once
#include "vmc/model_factory.hpp"
#include "vmc/size_law.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace vmc {
struct ParallelContext { int rank=0; int size=1; };

struct EnergyEstimate {
    int L=0;
    std::size_t N=0;
    std::uint64_t samples=0;
    double E_per_site=0.0;
    double E_per_site_sem=0.0;
    double variance=0.0;
    double vscore=0.0;
    double acceptance=0.0;
};

struct EnergyMCOptions {
    std::uint64_t nsamp=2000;
    std::size_t therm_sweeps=100;
    std::size_t stride_sweeps=1;
    std::size_t refresh=128;
    double global_prob=0.2;
    std::size_t blocks=8;
};

EnergyEstimate evaluate_energy_only(
    ModelKind kind,int L,const std::vector<double>& params,std::uint64_t seed,
    const EnergyMCOptions& options,const ParallelContext& parallel);

struct ValidationSummary {
    std::vector<EnergyEstimate> per_size;
    double mean_E_per_site=0.0;
    double propagated_sem=0.0;
};
ValidationSummary validate_raw_law_energy(
    ModelKind kind,const std::vector<int>& sizes,const std::vector<std::string>& bases,
    const RealMatrix& raw_coeff,const std::vector<std::uint64_t>& seeds,
    const EnergyMCOptions& options,const ParallelContext& parallel);

struct FoundationOptions {
    int niter=100;
    std::uint64_t nsamp=500;
    std::size_t initial_therm_sweeps=100;
    std::size_t retherm_sweeps=5;
    std::size_t stride_sweeps=1;
    std::size_t refresh=128;
    double global_prob=0.2;
    std::uint64_t seed=301;
    double eta=0.02;
    double diag=0.05;
    double hrel=2e-4;
    std::vector<double> adaptive_hrel_list;
    double adaptive_condition_max=1e6;
    double adaptive_gradient_max=1.0;
    double trust_radius=0.0;
    std::string basis_transform="none";
    int validate_every=10;
    EnergyMCOptions checkpoint_mc;
    std::vector<std::uint64_t> checkpoint_seeds{11,23};
    std::string output_dir;
};

struct FoundationResult {
    std::vector<std::string> bases;
    BoolMatrix train_mask;
    ParameterBasisTransform transform;
    RealMatrix best_coeff_raw;
    RealMatrix last_coeff_raw;
    RealMatrix best_coeff_internal;
    RealMatrix last_coeff_internal;
    int best_iter=0;
    double best_mean_E_per_site=0.0;
    double last_mean_train_E_per_site=0.0;
    int n_trainable_coefficients=0;
    double last_sr_condition=0.0;
    double last_selected_hrel=0.0;
    bool last_adaptive_update_skipped=false;
};

FoundationResult optimize_foundation(
    ModelKind kind,const std::vector<int>& sizes,const std::vector<std::string>& bases,
    const RealMatrix& initial_raw_coeff,const BoolMatrix& train_mask,
    const FoundationOptions& options,const ParallelContext& parallel);
}
