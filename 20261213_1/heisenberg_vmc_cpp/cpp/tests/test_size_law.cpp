#include "vmc/model_selection.hpp"
#include "vmc/bethe.hpp"
#include "vmc/size_law.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool x,const char*msg){if(!x)throw std::runtime_error(msg);}
bool near(double a,double b,double tol=1e-10){return std::abs(a-b)<=tol*(1+std::max(std::abs(a),std::abs(b)));}
}
int main(){
    using namespace vmc;
    auto cand=generate_global_basis_candidates({"1","invL","logL_over_L","invL2"});
    check(cand.size()==15,"expected 15 nonempty subsets");
    bool pure=false;for(auto&c:cand)if(c==std::vector<std::string>{"logL_over_L"})pure=true;check(pure,"pure logL/L missing");

    std::vector<std::string>b={"invL","logL_over_L"};std::vector<int>L={8,12,16,20};
    BoolMatrix mask={{1,1}};auto tr=fit_parameter_basis_transform(b,L,{"m"},mask,ModelKind::Chain,"orthonormal");
    for(std::size_t i=0;i<2;++i)for(std::size_t j=0;j<2;++j){double g=0;for(int l:L){auto z=tr.parameter_matrix(l,n_sites(ModelKind::Chain,l))[0];g+=z[i]*z[j];}g/=L.size();check(near(g,i==j?1.0:0.0,2e-9),"orthonormal gram mismatch");}
    RealMatrix raw={{0.7,-0.2}};auto internal=tr.coeff_from_raw(raw);auto back=tr.coeff_to_raw(internal);check(near(back[0][0],raw[0][0])&&near(back[0][1],raw[0][1]),"raw/internal roundtrip failed");
    for(int l:{8,14,28}){
        auto rb=raw_basis_vector(b,l,n_sites(ModelKind::Chain,l));
        auto zb=tr.parameter_matrix(l,n_sites(ModelKind::Chain,l))[0];
        double xr=0,xi=0;for(std::size_t k=0;k<b.size();++k){xr+=raw[0][k]*rb[k];xi+=internal[0][k]*zb[k];}
        check(near(xr,xi),"transform changed physical law");
    }

    std::vector<std::string>b2={"1","invL"};BoolMatrix sparse={{0,1},{1,0}};auto tr2=fit_parameter_basis_transform(b2,L,{"m","d"},sparse,ModelKind::Chain,"orthonormal");check(std::abs(tr2.matrices[0][1][0])<1e-14,"pure invL acquired hidden constant");check(std::abs(tr2.matrices[1][0][1])<1e-14,"constant acquired hidden invL");

    auto cm=full_constant_mask(3,{"1","invL","logL_over_L"});auto moves=parameterwise_stepwise_moves({"m","d","g"},{"1","invL","logL_over_L"},cm);bool swap=false;for(auto&m:moves)if(m.kind=="swap"&&m.parameter=="m"&&m.old_basis=="1"&&m.new_basis=="invL"){swap=true;check(m.mask[0][0]==0&&m.mask[0][1]==1,"swap mask wrong");}check(swap,"constant->pure invL swap missing");

    std::vector<SelectionRecord> rec(2);rec[0].name="constant";rec[0].bases={"1"};rec[0].n_trainable_coefficients=3;rec[0].n_nonconstant_trainable_coefficients=0;rec[0].n_parameters_without_constant=0;rec[0].validation_mean_E_per_site=-.5000;rec[0].validation_sem=.001;rec[1].name="pure";rec[1].bases={"invL"};rec[1].n_trainable_coefficients=3;rec[1].n_nonconstant_trainable_coefficients=3;rec[1].n_parameters_without_constant=3;rec[1].validation_mean_E_per_site=-.5005;rec[1].validation_sem=.001;auto&ch=choose_simplest_within_error(rec,1.0);check(ch.name=="constant","simplicity tie-break failed");rec[1].validation_mean_E_per_site=-.502;rec[1].validation_sem=.0001;rec[0].validation_sem=.0001;auto&ch2=choose_simplest_within_error(rec,1.0);check(ch2.name=="pure","resolved pure-law improvement failed");

    auto proj=project_raw_coefficients(ModelKind::Chain,{"a","b"},{"invL"},{.01,-.02},L,{{1},{1}});double mse=0,zero=0;for(int l:L){double f=size_basis_value("invL",l,n_sites(ModelKind::Chain,l));for(int p=0;p<2;++p){double target=p?-.02:.01,d=proj[p][0]*f-target;mse+=d*d;zero+=target*target;}}check(mse<zero,"pure-law initialization projection failed");
    auto bethe=solve_bethe_ground_state(8);check(near(bethe.E_per_site,-0.4563866761171469,1e-12),"Bethe L8 mismatch");
    std::cout<<"PASS size_law_model_selection\n";
}
