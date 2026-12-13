#pragma once
#include "vmc/size_law.hpp"
#include <string>
#include <tuple>
#include <vector>

namespace vmc {
struct MaskMove {
    std::string name;
    std::string kind;
    std::string parameter;
    std::string old_basis;
    std::string new_basis;
    BoolMatrix mask;
};

std::vector<std::vector<std::string>> generate_global_basis_candidates(
    const std::vector<std::string>& library,std::size_t max_terms=0);
BoolMatrix full_constant_mask(std::size_t nparam,const std::vector<std::string>& bases);
std::vector<MaskMove> parameterwise_stepwise_moves(
    const std::vector<std::string>& param_names,const std::vector<std::string>& bases,
    const BoolMatrix& current_mask);
std::string candidate_id(const std::vector<std::string>& bases,const BoolMatrix* mask=nullptr);
std::vector<std::string> active_union(const std::vector<std::string>& full_bases,const BoolMatrix& mask);
BoolMatrix restrict_mask(const std::vector<std::string>& full_bases,const BoolMatrix& full_mask,const std::vector<std::string>& active_bases);

struct SelectionRecord {
    std::string name;
    std::vector<std::string> bases;
    BoolMatrix train_mask;
    RealMatrix best_coeff;
    int best_iter=0;
    double best_train_mean_E_per_site=0.0;
    double validation_mean_E_per_site=0.0;
    double validation_sem=0.0;
    int n_trainable_coefficients=0;
    int n_nonconstant_trainable_coefficients=0;
    int n_parameters_without_constant=0;
    std::string move_name;
    std::string move_kind;
    BoolMatrix full_mask;
};

bool within_selection_band(const SelectionRecord& record,const SelectionRecord& best,double sigma=1.0);
const SelectionRecord& numerical_best(const std::vector<SelectionRecord>& records);
const SelectionRecord& choose_simplest_within_error(
    const std::vector<SelectionRecord>& records,double sigma,
    std::vector<std::size_t>* eligible_indices=nullptr,
    std::size_t* numerical_best_index=nullptr);
}
