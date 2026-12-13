#include "vmc/size_law.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vmc {
namespace {
std::vector<double> mat_vec(const RealMatrix& A,const std::vector<double>& x){
    std::vector<double> y(A.size(),0.0);
    for(std::size_t i=0;i<A.size();++i){
        if(A[i].size()!=x.size()) throw std::invalid_argument("matrix/vector dimension mismatch");
        for(std::size_t j=0;j<x.size();++j)y[i]+=A[i][j]*x[j];
    }
    return y;
}
std::vector<double> row_times_matrix(const std::vector<double>& x,const RealMatrix& A){
    if(A.size()!=x.size()) throw std::invalid_argument("row/matrix dimension mismatch");
    std::size_t n=A.empty()?0:A.front().size();
    std::vector<double> y(n,0.0);
    for(std::size_t i=0;i<x.size();++i){
        if(A[i].size()!=n) throw std::invalid_argument("ragged matrix");
        for(std::size_t j=0;j<n;++j)y[j]+=x[i]*A[i][j];
    }
    return y;
}
std::vector<double> solve_real(RealMatrix A,std::vector<double>b){
    std::size_t n=A.size(); if(b.size()!=n)throw std::invalid_argument("solve dimension mismatch");
    for(auto&r:A)if(r.size()!=n)throw std::invalid_argument("solve requires square matrix");
    for(std::size_t c=0;c<n;++c){
        std::size_t piv=c; double best=std::abs(A[c][c]);
        for(std::size_t r=c+1;r<n;++r) if(std::abs(A[r][c])>best){best=std::abs(A[r][c]);piv=r;}
        if(best<1e-14) throw std::runtime_error("singular real matrix");
        if(piv!=c){std::swap(A[piv],A[c]);std::swap(b[piv],b[c]);}
        double d=A[c][c]; for(std::size_t j=c;j<n;++j)A[c][j]/=d; b[c]/=d;
        for(std::size_t r=0;r<n;++r){if(r==c)continue;double f=A[r][c];for(std::size_t j=c;j<n;++j)A[r][j]-=f*A[c][j];b[r]-=f*b[c];}
    }
    return b;
}
RealMatrix inverse(const RealMatrix&A){
    std::size_t n=A.size(); for(auto&r:A)if(r.size()!=n)throw std::invalid_argument("inverse requires square matrix");
    RealMatrix out(n,std::vector<double>(n,0.0));
    for(std::size_t j=0;j<n;++j){std::vector<double>b(n,0.0);b[j]=1.0;auto x=solve_real(A,b);for(std::size_t i=0;i<n;++i)out[i][j]=x[i];}
    return out;
}
RealMatrix fit_basis_transform_matrix(const std::vector<std::string>& bases,const std::vector<int>& sizes,ModelKind kind,const std::string&mode,double eps,std::vector<std::string>*labels){
    if(bases.empty()||sizes.empty())throw std::invalid_argument("basis set and training sizes must be nonempty");
    if(mode!="none"&&mode!="center-normalize"&&mode!="orthonormal")throw std::invalid_argument("unknown basis transform mode: "+mode);
    auto it=std::find(bases.begin(),bases.end(),"1"); if(it!=bases.end()&&it!=bases.begin())throw std::invalid_argument("constant basis 1 must be first when present");
    std::size_t nb=bases.size();
    RealMatrix B(sizes.size(),std::vector<double>(nb));
    for(std::size_t r=0;r<sizes.size();++r)B[r]=raw_basis_vector(bases,sizes[r],n_sites(kind,sizes[r]));
    if(mode=="none"){
        RealMatrix I(nb,std::vector<double>(nb));for(std::size_t i=0;i<nb;++i)I[i][i]=1;
        if(labels) *labels=bases;
        return I;
    }
    if(sizes.size()<nb)throw std::invalid_argument("basis transform needs at least as many training sizes as active basis functions");
    bool has_const=bases.front()=="1";
    std::vector<std::vector<double>> rows; std::vector<std::string> labs;
    std::size_t start=0;
    if(has_const){std::vector<double>e(nb,0);e[0]=1;rows.push_back(e);labs.push_back("1");start=1;}
    auto feature=[&](const std::vector<double>&v){std::vector<double>f(B.size(),0);for(std::size_t r=0;r<B.size();++r)for(std::size_t j=0;j<nb;++j)f[r]+=B[r][j]*v[j];return f;};
    for(std::size_t j=start;j<nb;++j){
        std::vector<double>v(nb,0);v[j]=1;
        if(has_const){auto f=feature(v);double mu=std::accumulate(f.begin(),f.end(),0.0)/f.size();for(std::size_t k=0;k<nb;++k)v[k]-=mu*rows[0][k];}
        if(mode=="orthonormal"){
            for(auto&q:rows){auto fq=feature(q),fv=feature(v);double den=0,num=0;for(std::size_t r=0;r<fq.size();++r){den+=fq[r]*fq[r];num+=fv[r]*fq[r];}den/=fq.size();num/=fq.size();if(den<=eps)throw std::runtime_error("degenerate transformed basis");double proj=num/den;for(std::size_t k=0;k<nb;++k)v[k]-=proj*q[k];}
        }
        auto f=feature(v);double rms=0;for(double z:f)rms+=z*z;rms=std::sqrt(rms/f.size());if(!std::isfinite(rms)||rms<=eps)throw std::runtime_error("linearly dependent basis on training sizes");for(double&z:v)z/=rms;
        auto fv=feature(v);double orient=0;for(std::size_t r=0;r<B.size();++r)orient+=fv[r]*B[r][j];if(orient<0)for(double&z:v)z=-z;
        rows.push_back(v);labs.push_back(bases[j]+(mode=="center-normalize"?"_cn":"_orth"));
    }
    if(rows.size()!=nb)throw std::runtime_error("basis transform construction failed");
    if(labels) *labels=labs;
    return rows;
}
}

bool valid_basis_name(const std::string&b){return b=="1"||b=="invL"||b=="invL2"||b=="invN"||b=="logL_over_L"||b=="invLogL";}
std::vector<std::string> normalize_basis_library(const std::vector<std::string>& in){
    std::vector<std::string>out;for(auto b:in){if(b.empty())continue;if(!valid_basis_name(b))throw std::invalid_argument("unknown basis: "+b);if(std::find(out.begin(),out.end(),b)==out.end())out.push_back(b);}auto it=std::find(out.begin(),out.end(),"1");if(it==out.end())out.insert(out.begin(),"1");else if(it!=out.begin()){out.erase(it);out.insert(out.begin(),"1");}return out;
}

double size_basis_value(const std::string&b,int L,std::size_t N){
    if(b=="1") return 1.0;
    if(b=="invL") return 1.0/double(L);
    if(b=="invL2") return 1.0/(double(L)*double(L));
    if(b=="invN") return 1.0/double(N);
    if(b=="logL_over_L") return std::log(double(L))/double(L);
    if(b=="invLogL"){
        if(L<=1) throw std::invalid_argument("invLogL requires L>1");
        return 1.0/std::log(double(L));
    }
    throw std::invalid_argument("unknown basis: "+b);
}
std::vector<double> raw_basis_vector(const std::vector<std::string>&bases,int L,std::size_t N){std::vector<double>v;v.reserve(bases.size());for(auto&b:bases)v.push_back(size_basis_value(b,L,N));return v;}

ParameterBasisTransform fit_parameter_basis_transform(const std::vector<std::string>&bases,const std::vector<int>&sizes,const std::vector<std::string>&params,const BoolMatrix&mask,ModelKind kind,const std::string&mode,double eps){
    if(mask.size()!=params.size())throw std::invalid_argument("train mask row mismatch");
    ParameterBasisTransform tr;tr.mode=mode;tr.bases=bases;tr.param_names=params;tr.train_mask=mask;tr.train_sizes=sizes;
    std::size_t nb=bases.size();
    for(std::size_t p=0;p<params.size();++p){if(mask[p].size()!=nb)throw std::invalid_argument("train mask column mismatch");RealMatrix M(nb,std::vector<double>(nb,0));for(std::size_t k=0;k<nb;++k)M[k][k]=1;std::vector<std::size_t>idx;for(std::size_t k=0;k<nb;++k)if(mask[p][k])idx.push_back(k);std::vector<std::string>labs=bases;if(!idx.empty()){std::vector<std::string>ab;for(auto k:idx)ab.push_back(bases[k]);std::vector<std::string>al;auto A=fit_basis_transform_matrix(ab,sizes,kind,mode,eps,&al);for(std::size_t i=0;i<idx.size();++i){for(std::size_t j=0;j<idx.size();++j)M[idx[i]][idx[j]]=A[i][j];labs[idx[i]]=al[i];}}tr.matrices.push_back(M);tr.labels_by_param.push_back(labs);}
    return tr;
}
RealMatrix ParameterBasisTransform::parameter_matrix(int L,std::size_t N)const{auto b=raw_basis_vector(bases,L,N);RealMatrix out(param_names.size());for(std::size_t p=0;p<param_names.size();++p)out[p]=mat_vec(matrices[p],b);return out;}
RealMatrix ParameterBasisTransform::coeff_to_raw(const RealMatrix&C)const{if(C.size()!=param_names.size())throw std::invalid_argument("coefficient row mismatch");RealMatrix out(C.size());for(std::size_t p=0;p<C.size();++p){if(C[p].size()!=bases.size())throw std::invalid_argument("coefficient column mismatch");out[p]=row_times_matrix(C[p],matrices[p]);}return out;}
RealMatrix ParameterBasisTransform::coeff_from_raw(const RealMatrix&C)const{if(C.size()!=param_names.size())throw std::invalid_argument("coefficient row mismatch");RealMatrix out(C.size());for(std::size_t p=0;p<C.size();++p){if(C[p].size()!=bases.size())throw std::invalid_argument("coefficient column mismatch");out[p]=row_times_matrix(C[p],inverse(matrices[p]));}return out;}
std::vector<std::string> coefficient_labels(const std::vector<std::string>&params,const ParameterBasisTransform&tr){if(params!=tr.param_names)throw std::invalid_argument("parameter names mismatch");std::vector<std::string>out;for(std::size_t p=0;p<params.size();++p)for(auto&b:tr.labels_by_param[p])out.push_back(params[p]+"__"+b);return out;}

std::vector<double> law_values(ModelKind kind,int L,const std::vector<std::string>&bases,const RealMatrix&C,const ParameterBasisTransform*tr){const auto&meta=model_metadata(kind);if(C.size()!=meta.param_names.size())throw std::invalid_argument("coefficient row count mismatch");RealMatrix B;if(tr)B=tr->parameter_matrix(L,n_sites(kind,L));else{auto b=raw_basis_vector(bases,L,n_sites(kind,L));B.assign(C.size(),b);}std::vector<double>x(C.size(),0);for(std::size_t p=0;p<C.size();++p){if(C[p].size()!=bases.size())throw std::invalid_argument("coefficient column count mismatch");for(std::size_t k=0;k<bases.size();++k)x[p]+=C[p][k]*B[p][k];}return x;}

RealMatrix project_raw_coefficients(ModelKind kind,const std::vector<std::string>&params,const std::vector<std::string>&bases,const std::vector<double>&init,const std::vector<int>&sizes,const BoolMatrix&mask,const std::vector<std::string>*source_bases,const RealMatrix*source_coeff){
    if(init.size()!=params.size()||mask.size()!=params.size()||sizes.empty())
        throw std::invalid_argument("projection dimension mismatch");
    std::size_t nb=bases.size();
    RealMatrix B(sizes.size(),std::vector<double>(nb));
    for(std::size_t r=0;r<sizes.size();++r)
        B[r]=raw_basis_vector(bases,sizes[r],n_sites(kind,sizes[r]));
    RealMatrix Y(sizes.size(),std::vector<double>(params.size()));
    if(source_bases&&source_coeff){
        if(source_coeff->size()!=params.size())
            throw std::invalid_argument("source coefficient row mismatch");
        for(std::size_t r=0;r<sizes.size();++r){
            auto bs=raw_basis_vector(*source_bases,sizes[r],n_sites(kind,sizes[r]));
            for(std::size_t p=0;p<params.size();++p){
                if((*source_coeff)[p].size()!=source_bases->size())
                    throw std::invalid_argument("source coefficient column mismatch");
                for(std::size_t k=0;k<bs.size();++k)
                    Y[r][p]+=(*source_coeff)[p][k]*bs[k];
            }
        }
    }else{
        for(auto&r:Y)
            for(std::size_t p=0;p<params.size();++p) r[p]=init[p];
    }
    RealMatrix C(params.size(),std::vector<double>(nb,0));
    for(std::size_t p=0;p<params.size();++p){if(mask[p].size()!=nb)throw std::invalid_argument("projection mask column mismatch");std::vector<std::size_t>idx;for(std::size_t k=0;k<nb;++k)if(mask[p][k])idx.push_back(k);if(idx.empty())throw std::invalid_argument("each parameter candidate needs at least one active basis");RealMatrix G(idx.size(),std::vector<double>(idx.size(),0));std::vector<double>rhs(idx.size(),0);for(std::size_t r=0;r<sizes.size();++r)for(std::size_t i=0;i<idx.size();++i){rhs[i]+=B[r][idx[i]]*Y[r][p];for(std::size_t j=0;j<idx.size();++j)G[i][j]+=B[r][idx[i]]*B[r][idx[j]];}double scale=0;for(std::size_t i=0;i<idx.size();++i)scale=std::max(scale,std::abs(G[i][i]));for(std::size_t i=0;i<idx.size();++i)G[i][i]+=1e-14*std::max(1.0,scale);auto coef=solve_real(G,rhs);for(std::size_t i=0;i<idx.size();++i)C[p][idx[i]]=coef[i];}
    return C;
}
}
