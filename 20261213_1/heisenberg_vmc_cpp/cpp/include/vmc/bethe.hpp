#pragma once
#include <vector>
namespace vmc {
struct BetheGroundState {
    int L=0;
    double E_total=0.0;
    double E_per_site=0.0;
    double residual_max=0.0;
    int iterations=0;
    std::vector<double> rapidities;
    std::vector<double> bethe_numbers;
};
BetheGroundState solve_bethe_ground_state(int L,double tol=2e-12,int max_iter=50,int max_backtrack=24);
}
