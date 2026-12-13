#include "vmc/linalg.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

extern "C" {
void zheev_(const char* jobz, const char* uplo, const int* n,
            std::complex<double>* a, const int* lda, double* w,
            std::complex<double>* work, const int* lwork, double* rwork, int* info);
void zgelss_(const int* m, const int* n, const int* nrhs,
             std::complex<double>* a, const int* lda,
             std::complex<double>* b, const int* ldb,
             double* s, const double* rcond, int* rank,
             std::complex<double>* work, const int* lwork,
             double* rwork, int* info);
}

namespace vmc {
namespace {
std::vector<Complex> to_col_major(const CMatrix& a) {
    std::vector<Complex> out(a.rows()*a.cols());
    for (std::size_t i=0;i<a.rows();++i)
        for (std::size_t j=0;j<a.cols();++j)
            out[j*a.rows()+i]=a(i,j);
    return out;
}
CMatrix from_col_major(const std::vector<Complex>& a,std::size_t rows,std::size_t cols) {
    CMatrix out(rows,cols);
    for (std::size_t i=0;i<rows;++i)
        for (std::size_t j=0;j<cols;++j)
            out(i,j)=a[j*rows+i];
    return out;
}
}

HermitianEigenResult hermitian_eigh(const CMatrix& ain) {
    if (ain.rows()!=ain.cols()) throw std::invalid_argument("hermitian_eigh requires square matrix");
    const int n=int(ain.rows()), lda=std::max(1,n);
    auto a=to_col_major(ain);
    std::vector<double> w(static_cast<std::size_t>(n), 0.0);
    std::vector<double> rwork(std::size_t(std::max(1,3*n-2)));
    int info=0,lwork=-1; Complex query;
    const char jobz='V',uplo='U';
    zheev_(&jobz,&uplo,&n,a.data(),&lda,w.data(),&query,&lwork,rwork.data(),&info);
    if(info!=0) throw std::runtime_error("zheev workspace query failed, info="+std::to_string(info));
    lwork=std::max(1,int(std::ceil(query.real())));
    std::vector<Complex> work(static_cast<std::size_t>(lwork), Complex{});
    zheev_(&jobz,&uplo,&n,a.data(),&lda,w.data(),work.data(),&lwork,rwork.data(),&info);
    if(info!=0) throw std::runtime_error("zheev failed, info="+std::to_string(info));
    return {std::move(w),from_col_major(a,std::size_t(n),std::size_t(n))};
}

CMatrix least_squares_solve(const CMatrix& ain,const CMatrix& bin,double rcond) {
    if (ain.rows()!=ain.cols()) throw std::invalid_argument("least_squares_solve currently requires square A");
    if (ain.rows()!=bin.rows()) throw std::invalid_argument("least_squares_solve dimension mismatch");
    const int m=int(ain.rows()),n=int(ain.cols()),nrhs=int(bin.cols());
    const int lda=std::max(1,m),ldb=std::max({1,m,n});
    auto a=to_col_major(ain);
    std::vector<Complex> b(std::size_t(ldb)*std::size_t(nrhs),Complex{});
    for(int j=0;j<nrhs;++j) for(int i=0;i<m;++i) b[std::size_t(j)*ldb+i]=bin(std::size_t(i),std::size_t(j));
    std::vector<double> s(std::size_t(std::min(m,n)));
    std::vector<double> rwork(std::size_t(std::max(1,5*std::min(m,n))));
    int rank=0,info=0,lwork=-1; Complex query;
    zgelss_(&m,&n,&nrhs,a.data(),&lda,b.data(),&ldb,s.data(),&rcond,&rank,&query,&lwork,rwork.data(),&info);
    if(info!=0) throw std::runtime_error("zgelss workspace query failed, info="+std::to_string(info));
    lwork=std::max(1,int(std::ceil(query.real())));
    std::vector<Complex> work(static_cast<std::size_t>(lwork), Complex{});
    zgelss_(&m,&n,&nrhs,a.data(),&lda,b.data(),&ldb,s.data(),&rcond,&rank,work.data(),&lwork,rwork.data(),&info);
    if(info!=0) throw std::runtime_error("zgelss failed, info="+std::to_string(info));
    CMatrix x{std::size_t(n),std::size_t(nrhs)};
    for(int j=0;j<nrhs;++j) for(int i=0;i<n;++i) x(std::size_t(i),std::size_t(j))=b[std::size_t(j)*ldb+i];
    return x;
}
}
