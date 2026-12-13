#include "vmc/streaming.hpp"
#include <algorithm>
#include <stdexcept>
#ifdef VMC_HAVE_MPI
#include <mpi.h>
#endif
namespace vmc {
void EvaluationAccumulator::add(Complex E,double mz2,Complex sq,Complex s2){
    ++count_;sumE_+=E;sumAbsE2_+=std::norm(E);sumMz2_+=mz2;sumSQ_+=sq.real();sumS2_+=s2.real();
}
void EvaluationAccumulator::merge(const EvaluationAccumulator&o){
    count_+=o.count_;sumE_+=o.sumE_;sumAbsE2_+=o.sumAbsE2_;sumMz2_+=o.sumMz2_;sumSQ_+=o.sumSQ_;sumS2_+=o.sumS2_;
}
EvaluationResult EvaluationAccumulator::finalize(std::size_t nsite)const{
    EvaluationResult r;r.count=count_;if(!count_)return r;const double inv=1.0/double(count_);r.mean_energy=sumE_*inv;
    r.variance=std::max(0.0,sumAbsE2_*inv-std::norm(r.mean_energy));
    r.vscore=std::norm(r.mean_energy)>0?double(nsite)*r.variance/std::norm(r.mean_energy):0.0;
    r.Mz2=sumMz2_*inv;r.SQ=sumSQ_*inv;r.S2=sumS2_*inv;return r;
}
void EvaluationAccumulator::set_raw(std::uint64_t c,Complex e,double e2,double mz2,double sq,double s2){count_=c;sumE_=e;sumAbsE2_=e2;sumMz2_=mz2;sumSQ_=sq;sumS2_=s2;}
SRAccumulator::SRAccumulator(std::size_t p):sumO_(p),sumOO_(p*p),sumOE_(p){}
void SRAccumulator::add(Complex E,const std::vector<Complex>& O){if(O.size()!=nparam())throw std::invalid_argument("SRAccumulator O size mismatch");++count_;sumE_+=E;for(std::size_t i=0;i<nparam();++i){sumO_[i]+=O[i];sumOE_[i]+=std::conj(O[i])*E;for(std::size_t j=0;j<nparam();++j)sumOO_[i*nparam()+j]+=std::conj(O[i])*O[j];}}
void SRAccumulator::merge(const SRAccumulator&o){if(o.nparam()!=nparam())throw std::invalid_argument("SRAccumulator merge mismatch");count_+=o.count_;sumE_+=o.sumE_;for(std::size_t i=0;i<sumO_.size();++i){sumO_[i]+=o.sumO_[i];sumOE_[i]+=o.sumOE_[i];}for(std::size_t i=0;i<sumOO_.size();++i)sumOO_[i]+=o.sumOO_[i];}
SRResult SRAccumulator::finalize()const{SRResult r;r.count=count_;r.mean_O.assign(nparam(),{});r.S.assign(nparam()*nparam(),0.0);r.g.assign(nparam(),0.0);if(!count_)return r;double inv=1.0/double(count_);r.mean_energy=sumE_*inv;for(std::size_t i=0;i<nparam();++i)r.mean_O[i]=sumO_[i]*inv;for(std::size_t i=0;i<nparam();++i){r.g[i]=2.0*std::real(sumOE_[i]*inv-std::conj(r.mean_O[i])*r.mean_energy);for(std::size_t j=0;j<nparam();++j)r.S[i*nparam()+j]=std::real(sumOO_[i*nparam()+j]*inv-std::conj(r.mean_O[i])*r.mean_O[j]);}return r;}
void SRAccumulator::set_raw(std::uint64_t c,Complex e,std::vector<Complex>o,std::vector<Complex>oo,std::vector<Complex>oe){count_=c;sumE_=e;sumO_=std::move(o);sumOO_=std::move(oo);sumOE_=std::move(oe);}
#ifdef VMC_HAVE_MPI
static void reduce_complex_vector(const std::vector<Complex>& in,std::vector<Complex>& out,MPI_Comm comm){std::vector<double>a(2*in.size()),b(2*in.size());for(std::size_t i=0;i<in.size();++i){a[2*i]=in[i].real();a[2*i+1]=in[i].imag();}MPI_Allreduce(a.data(),b.data(),int(b.size()),MPI_DOUBLE,MPI_SUM,comm);out.resize(in.size());for(std::size_t i=0;i<in.size();++i)out[i]={b[2*i],b[2*i+1]};}
SRAccumulator allreduce(const SRAccumulator& local,MPI_Comm comm){unsigned long long lc=local.count(),gc=0;MPI_Allreduce(&lc,&gc,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);double e[2]={local.sum_energy().real(),local.sum_energy().imag()},ge[2]={};MPI_Allreduce(e,ge,2,MPI_DOUBLE,MPI_SUM,comm);std::vector<Complex>o,oo,oe;reduce_complex_vector(local.sum_O(),o,comm);reduce_complex_vector(local.sum_OO(),oo,comm);reduce_complex_vector(local.sum_OE(),oe,comm);SRAccumulator out(local.nparam());out.set_raw(gc,{ge[0],ge[1]},std::move(o),std::move(oo),std::move(oe));return out;}
EvaluationAccumulator allreduce(const EvaluationAccumulator& local,MPI_Comm comm){
    unsigned long long lc=local.count(),gc=0;MPI_Allreduce(&lc,&gc,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);
    double a[7]={local.sum_energy().real(),local.sum_energy().imag(),local.sum_abs_energy2(),local.sum_mz2(),local.sum_sq(),local.sum_s2(),0.0},b[7]={};
    MPI_Allreduce(a,b,7,MPI_DOUBLE,MPI_SUM,comm);EvaluationAccumulator out;out.set_raw(gc,{b[0],b[1]},b[2],b[3],b[4],b[5]);return out;
}
SRAccumulator global_allreduce(const SRAccumulator& local){return allreduce(local,MPI_COMM_WORLD);}
EvaluationAccumulator global_allreduce(const EvaluationAccumulator& local){return allreduce(local,MPI_COMM_WORLD);}
#else
SRAccumulator global_allreduce(const SRAccumulator& local){return local;}
EvaluationAccumulator global_allreduce(const EvaluationAccumulator& local){return local;}
#endif
}
