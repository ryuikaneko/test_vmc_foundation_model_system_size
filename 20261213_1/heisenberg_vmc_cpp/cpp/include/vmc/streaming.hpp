#pragma once
#include "vmc/matrix.hpp"
#include <cstdint>
#include <vector>
#ifdef VMC_HAVE_MPI
#include <mpi.h>
#endif
namespace vmc {
struct EvaluationResult {
    std::uint64_t count=0;
    Complex mean_energy={};
    double variance=0.0;
    double vscore=0.0;
    double Mz2=0.0;
    double SQ=0.0;
    double S2=0.0;
};
class EvaluationAccumulator {
public:
    void add(Complex energy,double mz2,Complex sq,Complex s2);
    void merge(const EvaluationAccumulator& other);
    EvaluationResult finalize(std::size_t nsite) const;
    std::uint64_t count() const{return count_;}
    Complex sum_energy() const{return sumE_;}
    double sum_abs_energy2() const{return sumAbsE2_;}
    double sum_mz2() const{return sumMz2_;}
    double sum_sq() const{return sumSQ_;}
    double sum_s2() const{return sumS2_;}
    void set_raw(std::uint64_t c,Complex e,double e2,double mz2,double sq,double s2);
private:
    std::uint64_t count_=0;
    Complex sumE_={};
    double sumAbsE2_=0.0,sumMz2_=0.0,sumSQ_=0.0,sumS2_=0.0;
};
struct SRResult { std::uint64_t count=0; Complex mean_energy={}; std::vector<Complex> mean_O; std::vector<double> S; std::vector<double> g; };
class SRAccumulator {
public:
    explicit SRAccumulator(std::size_t nparam=0);
    void add(Complex energy,const std::vector<Complex>& O);
    void merge(const SRAccumulator& other);
    SRResult finalize() const;
    std::uint64_t count() const{return count_;}
    std::size_t nparam() const{return sumO_.size();}
    const Complex& sum_energy() const{return sumE_;}
    const std::vector<Complex>& sum_O() const{return sumO_;}
    const std::vector<Complex>& sum_OO() const{return sumOO_;}
    const std::vector<Complex>& sum_OE() const{return sumOE_;}
    void set_raw(std::uint64_t count,Complex sumE,std::vector<Complex> sumO,std::vector<Complex> sumOO,std::vector<Complex> sumOE);
private:
    std::uint64_t count_=0;Complex sumE_={};std::vector<Complex> sumO_,sumOO_,sumOE_;
};
#ifdef VMC_HAVE_MPI
SRAccumulator allreduce(const SRAccumulator& local, MPI_Comm comm);
EvaluationAccumulator allreduce(const EvaluationAccumulator& local, MPI_Comm comm);
#endif
SRAccumulator global_allreduce(const SRAccumulator& local);
EvaluationAccumulator global_allreduce(const EvaluationAccumulator& local);
}
