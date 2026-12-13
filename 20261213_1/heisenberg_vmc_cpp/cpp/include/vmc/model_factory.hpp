#pragma once
#include "vmc/model_state.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace vmc {
enum class ModelKind { Chain, Square, Triangular };
struct ModelMetadata {
    ModelKind kind;
    std::string name;
    std::vector<std::string> param_names;
    std::vector<int> f_param_indices;
    int jastrow_param_index=-1;
    int phase_param_index=-1;
    double mz2_scale=1.0;
};

ModelKind parse_model_kind(const std::string& name);
const ModelMetadata& model_metadata(ModelKind kind);
std::size_t n_sites(ModelKind kind,int L);
ModelState build_model(ModelKind kind,int L,const std::vector<double>& params);
CMatrix jastrow_basis(ModelKind kind,int L);
double phase_generator(ModelKind kind,int L,const std::vector<std::int8_t>& spins);
}
