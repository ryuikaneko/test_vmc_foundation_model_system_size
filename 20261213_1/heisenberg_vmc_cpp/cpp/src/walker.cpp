#include "vmc/walker.hpp"
#include "vmc/physics.hpp"
#include <stdexcept>
namespace vmc {
PersistentWalker::PersistentWalker(const ModelState& model, std::vector<std::int8_t> spins):model_(&model),spins_(std::move(spins)) {
    model.validate(); if (spins_.size()!=model.nsite) throw std::invalid_argument("walker spin length mismatch"); refresh();
}
void PersistentWalker::refresh(){ auto s=refresh_log_state(model_->F,spins_);pf_=s.pf;Ainv_=std::move(s.Ainv);G_=std::move(s.G);orb_=std::move(s.orb);h_=jastrow_field(*model_,spins_); }
Complex PersistentWalker::ratio(int p,int q) const { if(spins_[std::size_t(p)]==spins_[std::size_t(q)]) return 0.0; return pf_ratio_two_spin_flip(model_->F,Ainv_,G_,orb_,spins_,p,q)*std::exp(jastrow_delta_two_flip(*model_,h_,spins_,p,q))*extra_phase_ratio(*model_,spins_,p,q); }
bool PersistentWalker::accept(int p,int q){ if(spins_[std::size_t(p)]==spins_[std::size_t(q)]) return false; Complex rr=accept_two_spin_flip(model_->F,Ainv_,G_,orb_,spins_,p,q);pf_=update_log_state(pf_,rr);jastrow_accept_two_flip(*model_,h_,spins_,p,q);spins_[std::size_t(p)]*=-1;spins_[std::size_t(q)]*=-1;return true; }
Complex PersistentWalker::energy() const { return local_energy(*model_,Ainv_,G_,orb_,spins_,h_); }
}
