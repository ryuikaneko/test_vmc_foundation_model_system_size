#pragma once
#include "vmc/model_factory.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace vmc {
using RealMatrix = std::vector<std::vector<double>>;
using BoolMatrix = std::vector<std::vector<int>>;

double size_basis_value(const std::string& basis,int L,std::size_t N);
std::vector<double> raw_basis_vector(const std::vector<std::string>& bases,int L,std::size_t N);

struct ParameterBasisTransform {
    std::string mode="none";
    std::vector<std::string> bases;
    std::vector<std::string> param_names;
    BoolMatrix train_mask;
    std::vector<RealMatrix> matrices; // per parameter, internal features = M * raw features
    std::vector<std::vector<std::string>> labels_by_param;
    std::vector<int> train_sizes;

    RealMatrix parameter_matrix(int L,std::size_t N) const;
    RealMatrix coeff_to_raw(const RealMatrix& internal) const;
    RealMatrix coeff_from_raw(const RealMatrix& raw) const;
};

ParameterBasisTransform fit_parameter_basis_transform(
    const std::vector<std::string>& bases,const std::vector<int>& sizes,
    const std::vector<std::string>& param_names,const BoolMatrix& train_mask,
    ModelKind kind,const std::string& mode="none",double eps=1e-12);

std::vector<double> law_values(
    ModelKind kind,int L,const std::vector<std::string>& bases,
    const RealMatrix& coeff,const ParameterBasisTransform* transform=nullptr);

RealMatrix project_raw_coefficients(
    ModelKind kind,const std::vector<std::string>& param_names,
    const std::vector<std::string>& bases,const std::vector<double>& init_params,
    const std::vector<int>& train_sizes,const BoolMatrix& mask,
    const std::vector<std::string>* source_bases=nullptr,
    const RealMatrix* source_coeff=nullptr);

std::vector<std::string> coefficient_labels(
    const std::vector<std::string>& param_names,
    const ParameterBasisTransform& transform);

bool valid_basis_name(const std::string& name);
std::vector<std::string> normalize_basis_library(const std::vector<std::string>& bases);
}
