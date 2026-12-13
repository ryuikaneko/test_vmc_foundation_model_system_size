#include "vmc/sampler.hpp"
#include "vmc/physics.hpp"
#include <cmath>
#include <stdexcept>
namespace vmc {
Sampler::Sampler(const ModelState& model, PersistentWalker walker, std::uint64_t seed, SamplerOptions options):model_(&model),walker_(std::move(walker)),rng_(seed),options_(options){}
std::pair<int,int> Sampler::choose_pair(){
    std::uniform_real_distribution<double> u01(0.0,1.0); const int n=int(model_->nsite);
    if(options_.global_proposal_probability>0.0 && u01(rng_)<options_.global_proposal_probability){
        std::uniform_int_distribution<int> di(0,n-1); int p=di(rng_); for(int k=0;k<4*n;++k){int q=di(rng_);if(q!=p && walker_.spins()[std::size_t(p)]!=walker_.spins()[std::size_t(q)])return {p,q};}
    }
    if(model_->bonds.empty()) throw std::runtime_error("cannot propose without bonds");
    std::uniform_int_distribution<std::size_t> db(0,model_->bonds.size()-1);auto b=model_->bonds[db(rng_)];return {b.i,b.j};
}
bool Sampler::proposal(){
    auto [p,q]=choose_pair();++proposals_;if(walker_.spins()[std::size_t(p)]==walker_.spins()[std::size_t(q)])return false;
    Complex r=walker_.ratio(p,q);double ar=std::abs(r);if(!(ar>1e-300) || !std::isfinite(ar))return false;
    const double lp=2.0*std::log(ar);std::uniform_real_distribution<double> u01(0.0,1.0);double u=std::max(u01(rng_),1e-300);
    if(std::log(u)<std::min(0.0,lp)){walker_.accept(p,q);++accepted_;++accepted_since_refresh_;if(options_.refresh_every_accepted && accepted_since_refresh_>=options_.refresh_every_accepted){walker_.refresh();accepted_since_refresh_=0;}return true;}return false;
}
void Sampler::sweep(){for(std::size_t k=0;k<model_->nsite;++k)proposal();}
void Sampler::sweeps(std::size_t count){for(std::size_t s=0;s<count;++s)sweep();}
Complex Sampler::sample_energy_after_stride(std::size_t stride_sweeps){sweeps(stride_sweeps);return walker_.energy();}
}
