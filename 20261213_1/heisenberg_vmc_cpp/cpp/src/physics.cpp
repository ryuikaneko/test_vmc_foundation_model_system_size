#include "vmc/physics.hpp"
#include "vmc/pfaffian.hpp"
#include <cmath>
namespace vmc {
std::vector<double> jastrow_field(const ModelState& model, const std::vector<std::int8_t>& spins) {
    std::vector<double> h(model.nsite,0.0);
    for (std::size_t i=0;i<model.nsite;++i) for (std::size_t j=0;j<model.nsite;++j) h[i]+=model.v(i,j)*double(spins[j]);
    return h;
}
double jastrow_delta_two_flip(const ModelState& model, const std::vector<double>& h,
                              const std::vector<std::int8_t>& spins, int p, int q) {
    const double dsp=-2.0*double(spins.at(std::size_t(p))), dsq=-2.0*double(spins.at(std::size_t(q)));
    return dsp*h.at(std::size_t(p))+dsq*h.at(std::size_t(q))
        +0.5*dsp*dsp*model.v(std::size_t(p),std::size_t(p))+0.5*dsq*dsq*model.v(std::size_t(q),std::size_t(q))
        +dsp*dsq*model.v(std::size_t(p),std::size_t(q));
}
void jastrow_accept_two_flip(const ModelState& model, std::vector<double>& h,
                             const std::vector<std::int8_t>& spins, int p, int q) {
    const double dsp=-2.0*double(spins.at(std::size_t(p))), dsq=-2.0*double(spins.at(std::size_t(q)));
    for (std::size_t i=0;i<model.nsite;++i) h[i]+=model.v(i,std::size_t(p))*dsp+model.v(i,std::size_t(q))*dsq;
}
double phase_delta_two_flip(const ModelState& model, const std::vector<std::int8_t>& spins, int p, int q) {
    if (model.triplets.empty()) return 0.0;
    double dx=0.0;
    for (const auto& t:model.triplets) {
        const bool hp=(t.a==p||t.b==p||t.c==p), hq=(t.a==q||t.b==q||t.c==q);
        if (hp==hq) continue;
        dx += -0.25*double(t.gamma)*double(spins[std::size_t(t.a)])*double(spins[std::size_t(t.b)])*double(spins[std::size_t(t.c)]);
    }
    return dx;
}
Complex extra_phase_ratio(const ModelState& model, const std::vector<std::int8_t>& spins, int p, int q) {
    if (model.beta==0.0 || model.triplets.empty()) return 1.0;
    return std::exp(Complex(0.0,model.beta*phase_delta_two_flip(model,spins,p,q)));
}
Complex local_energy(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                     const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                     const std::vector<double>& h) {
    Complex e=0.0;
    for (const auto& b:model.bonds) {
        e += 0.25*b.coupling*double(spins[std::size_t(b.i)])*double(spins[std::size_t(b.j)]);
        if (spins[std::size_t(b.i)]!=spins[std::size_t(b.j)]) {
            const Complex r=pf_ratio_two_spin_flip(model.F,Ainv,G,orb,spins,b.i,b.j);
            const double dj=jastrow_delta_two_flip(model,h,spins,b.i,b.j);
            e += 0.5*b.coupling*r*std::exp(dj)*extra_phase_ratio(model,spins,b.i,b.j);
        }
    }
    return e;
}

Complex pair_flip_ratio(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                        const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                        const std::vector<double>& h, int i, int j) {
    if (spins[std::size_t(i)]==spins[std::size_t(j)]) return 0.0;
    const Complex r=pf_ratio_two_spin_flip(model.F,Ainv,G,orb,spins,i,j);
    return r*std::exp(jastrow_delta_two_flip(model,h,spins,i,j))*extra_phase_ratio(model,spins,i,j);
}

static ObservableMeasurement observables_impl(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                                               const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                                               const std::vector<double>& h,
                                               const std::vector<std::pair<int,int>>* sampled) {
    const std::size_t n=model.nsite;
    double re=0.0,im=0.0;
    for(std::size_t i=0;i<n;++i){
        const double c=model.order_cos.empty()?1.0:model.order_cos[i];
        const double s=model.order_sin.empty()?0.0:model.order_sin[i];
        re+=double(spins[i])*c; im+=double(spins[i])*s;
    }
    ObservableMeasurement out;
    out.Mz2=(re*re+im*im)/(double(n)*double(n));
    Complex acc_order=0.0,acc_off=0.0;
    double scale=1.0;
    if(sampled){
        const std::size_t P=n*(n-1)/2;
        if(sampled->empty()) return out;
        scale=double(P)/double(sampled->size());
        for(const auto& ij:*sampled){
            const int i=ij.first,j=ij.second;
            const Complex flip=pair_flip_ratio(model,Ainv,G,orb,spins,h,i,j);
            const Complex dot2=0.5*double(spins[std::size_t(i)])*double(spins[std::size_t(j)])+flip;
            const double ci=model.order_cos.empty()?1.0:model.order_cos[std::size_t(i)];
            const double cj=model.order_cos.empty()?1.0:model.order_cos[std::size_t(j)];
            const double si=model.order_sin.empty()?0.0:model.order_sin[std::size_t(i)];
            const double sj=model.order_sin.empty()?0.0:model.order_sin[std::size_t(j)];
            acc_order+=(ci*cj+si*sj)*dot2; acc_off+=flip;
        }
    } else {
        for(std::size_t i=0;i+1<n;++i) for(std::size_t j=i+1;j<n;++j){
            const Complex flip=pair_flip_ratio(model,Ainv,G,orb,spins,h,int(i),int(j));
            const Complex dot2=0.5*double(spins[i])*double(spins[j])+flip;
            const double ci=model.order_cos.empty()?1.0:model.order_cos[i];
            const double cj=model.order_cos.empty()?1.0:model.order_cos[j];
            const double si=model.order_sin.empty()?0.0:model.order_sin[i];
            const double sj=model.order_sin.empty()?0.0:model.order_sin[j];
            acc_order+=(ci*cj+si*sj)*dot2; acc_off+=flip;
        }
    }
    out.SQ=(0.75*double(n)+scale*acc_order)/double(n);
    out.S2=double(n)/2.0+scale*acc_off;
    return out;
}

ObservableMeasurement observables_exact(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                                        const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                                        const std::vector<double>& h) {
    return observables_impl(model,Ainv,G,orb,spins,h,nullptr);
}

ObservableMeasurement observables_sampled_pairs(const ModelState& model, const CMatrix& Ainv, const CMatrix& G,
                                                const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                                                const std::vector<double>& h,
                                                const std::vector<std::pair<int,int>>& pairs) {
    return observables_impl(model,Ainv,G,orb,spins,h,&pairs);
}
}
