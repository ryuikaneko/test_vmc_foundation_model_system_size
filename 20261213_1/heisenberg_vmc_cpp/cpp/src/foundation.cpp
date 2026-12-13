#include "vmc/foundation.hpp"
#include "vmc/linalg.hpp"
#include "vmc/pfaffian.hpp"
#include "vmc/physics.hpp"
#include "vmc/sampler.hpp"
#include "vmc/streaming.hpp"
#include "vmc/walker.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#ifdef VMC_HAVE_MPI
#include <mpi.h>
#endif

namespace vmc {
namespace {
std::uint64_t sum_u64(std::uint64_t x){
#ifdef VMC_HAVE_MPI
    unsigned long long a=x,b=0;MPI_Allreduce(&a,&b,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);return b;
#else
    return x;
#endif
}
std::vector<double> gather_doubles(const std::vector<double>&local,const ParallelContext&p){
#ifdef VMC_HAVE_MPI
    std::vector<double>all;if(p.rank==0)all.resize(local.size()*std::size_t(p.size));MPI_Gather(local.data(),int(local.size()),MPI_DOUBLE,p.rank==0?all.data():nullptr,int(local.size()),MPI_DOUBLE,0,MPI_COMM_WORLD);return all;
#else
    (void)p;return local;
#endif
}
void bcast_matrix(RealMatrix&C,const ParallelContext&p){
    (void)p;
#ifdef VMC_HAVE_MPI
    std::vector<double>flat;for(auto&r:C)for(double z:r)flat.push_back(z);MPI_Bcast(flat.data(),int(flat.size()),MPI_DOUBLE,0,MPI_COMM_WORLD);std::size_t q=0;for(auto&r:C)for(double&z:r)z=flat[q++];
#else
    (void)C;
#endif
}
std::vector<std::int8_t> random_sz0(std::size_t n,std::mt19937_64&rng){if(n%2)throw std::invalid_argument("Sz=0 requires even N");std::vector<std::int8_t>s(n,-1);std::vector<std::size_t>idx(n);std::iota(idx.begin(),idx.end(),0);std::shuffle(idx.begin(),idx.end(),rng);for(std::size_t k=0;k<n/2;++k)s[idx[k]]=1;return s;}
PersistentWalker make_walker(const ModelState&m,std::mt19937_64&rng,const std::vector<std::int8_t>*preferred=nullptr){if(preferred){try{return PersistentWalker(m,*preferred);}catch(...){}}for(int t=0;t<128;++t){auto s=random_sz0(m.nsite,rng);try{auto w=PersistentWalker(m,std::move(s));if(std::isfinite(w.logphase().logabs)&&std::abs(w.logphase().phase)>0)return w;}catch(...){}}throw std::runtime_error("could not find nonzero-Pfaffian Sz=0 initial configuration");}
double jastrow_log_derivative(const CMatrix&B,const std::vector<std::int8_t>&s){double z=0;for(std::size_t i=0;i<s.size();++i)for(std::size_t j=0;j<s.size();++j)z+=double(s[i])*B(i,j).real()*double(s[j]);return .5*z;}
std::vector<CMatrix> finite_difference_dF(ModelKind kind,int L,const std::vector<double>&x,double hrel){const auto&meta=model_metadata(kind);std::vector<CMatrix>d(meta.param_names.size());for(int kk:meta.f_param_indices){std::size_t k=std::size_t(kk);double h=hrel*std::max(1.0,std::abs(x[k]));auto xp=x,xm=x;xp[k]+=h;xm[k]-=h;auto fp=build_model(kind,L,xp).F;auto fm=build_model(kind,L,xm).F;d[k]=CMatrix(fp.rows(),fp.cols());for(std::size_t i=0;i<fp.rows();++i)for(std::size_t j=0;j<fp.cols();++j)d[k](i,j)=(fp(i,j)-fm(i,j))/(2*h);}return d;}
std::vector<Complex> log_derivatives(ModelKind kind,int L,const PersistentWalker&w,const std::vector<CMatrix>&dF,const CMatrix&B){const auto&meta=model_metadata(kind);std::vector<Complex>O(meta.param_names.size());for(int kk:meta.f_param_indices){std::size_t k=std::size_t(kk);O[k]=log_derivative_dF(w.ainv(),w.orbitals(),dF[k]);}if(meta.jastrow_param_index>=0)O[std::size_t(meta.jastrow_param_index)]=jastrow_log_derivative(B,w.spins());if(meta.phase_param_index>=0)O[std::size_t(meta.phase_param_index)]=Complex(0,phase_generator(kind,L,w.spins()));return O;}
std::vector<double> solve_real(std::vector<double>A,std::vector<double>b,std::size_t n){for(std::size_t c=0;c<n;++c){std::size_t piv=c;double best=std::abs(A[c*n+c]);for(std::size_t r=c+1;r<n;++r)if(std::abs(A[r*n+c])>best){best=std::abs(A[r*n+c]);piv=r;}if(best<1e-14)throw std::runtime_error("singular SR matrix");if(piv!=c){for(std::size_t j=c;j<n;++j)std::swap(A[c*n+j],A[piv*n+j]);std::swap(b[c],b[piv]);}double d=A[c*n+c];for(std::size_t j=c;j<n;++j)A[c*n+j]/=d;b[c]/=d;for(std::size_t r=0;r<n;++r){if(r==c)continue;double f=A[r*n+c];for(std::size_t j=c;j<n;++j)A[r*n+j]-=f*A[c*n+j];b[r]-=f*b[c];}}return b;}
double norm(const std::vector<double>&v){double s=0;for(double z:v)s+=z*z;return std::sqrt(s);}
double cosine(const std::vector<double>&a,const std::vector<double>&b){double na=norm(a),nb=norm(b);if(na<1e-30||nb<1e-30)return std::numeric_limits<double>::quiet_NaN();double z=0;for(std::size_t i=0;i<a.size();++i)z+=a[i]*b[i];return z/(na*nb);}
double sem(const std::vector<double>&v){if(v.size()<2)return 0.0;double m=std::accumulate(v.begin(),v.end(),0.0)/v.size(),s=0;for(double x:v)s+=(x-m)*(x-m);return std::sqrt(s/(v.size()-1)/v.size());}
std::pair<std::vector<double>,double> regularize(const std::vector<double>&S,std::size_t n,double diag){std::vector<double>A=S;for(std::size_t i=0;i<n;++i)A[i*n+i]+=diag*(S[i*n+i]+1e-8)+1e-8;CMatrix H(n,n);for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)H(i,j)=0.5*(A[i*n+j]+A[j*n+i]);auto eig=hermitian_eigh(H).eigenvalues;double mn=eig.empty()?1:std::max(eig.front(),1e-30),mx=eig.empty()?1:eig.back();return {A,mx/mn};}
std::string matrix_json(const RealMatrix&C){std::ostringstream o;o<<std::setprecision(17)<<'[';for(std::size_t i=0;i<C.size();++i){if(i)o<<',';o<<'[';for(std::size_t j=0;j<C[i].size();++j){if(j)o<<',';o<<C[i][j];}o<<']';}o<<']';return o.str();}
std::string mask_json(const BoolMatrix&C){std::ostringstream o;o<<'[';for(std::size_t i=0;i<C.size();++i){if(i)o<<',';o<<'[';for(std::size_t j=0;j<C[i].size();++j){if(j)o<<',';o<<C[i][j];}o<<']';}o<<']';return o.str();}
std::string string_array_json(const std::vector<std::string>&x){std::ostringstream o;o<<'[';for(std::size_t i=0;i<x.size();++i){if(i)o<<',';o<<'"'<<x[i]<<'"';}o<<']';return o.str();}
}

EnergyEstimate evaluate_energy_only(ModelKind kind,int L,const std::vector<double>&params,std::uint64_t seed,const EnergyMCOptions&o,const ParallelContext&p){auto model=build_model(kind,L,params);std::uint64_t local_target=0;for(std::uint64_t k=std::uint64_t(p.rank);k<o.nsamp;k+=std::uint64_t(p.size))++local_target;std::mt19937_64 init_rng(seed+7919ull*p.rank);auto walker=make_walker(model,init_rng);SamplerOptions so;so.global_proposal_probability=o.global_prob;so.refresh_every_accepted=o.refresh;Sampler sampler(model,std::move(walker),seed+65537ull*p.rank,so);sampler.sweeps(o.therm_sweeps);std::size_t nb=std::max<std::size_t>(1,o.blocks);std::vector<EvaluationAccumulator>blocks(nb);EvaluationAccumulator local;for(std::uint64_t s=0;s<local_target;++s){sampler.sweeps(o.stride_sweeps);auto E=sampler.walker().energy();local.add(E,0,0,0);std::size_t bi=local_target?std::min<std::size_t>(nb-1,std::size_t((s*nb)/local_target)):0;blocks[bi].add(E,0,0,0);}auto global=global_allreduce(local).finalize(model.nsite);std::vector<double>loc(nb,std::numeric_limits<double>::quiet_NaN());for(std::size_t i=0;i<nb;++i)if(blocks[i].count())loc[i]=blocks[i].finalize(model.nsite).mean_energy.real()/model.nsite;auto all=gather_doubles(loc,p);double err=0;if(p.rank==0){std::vector<double>v;for(double z:all)if(std::isfinite(z))v.push_back(z);err=sem(v);}
#ifdef VMC_HAVE_MPI
MPI_Bcast(&err,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#endif
EnergyEstimate r;r.L=L;r.N=model.nsite;r.samples=global.count;r.E_per_site=global.mean_energy.real()/model.nsite;r.E_per_site_sem=err;r.variance=global.variance;r.vscore=global.vscore;r.acceptance=double(sum_u64(sampler.accepted()))/std::max<std::uint64_t>(1,sum_u64(sampler.proposals()));return r;}

ValidationSummary validate_raw_law_energy(ModelKind kind,const std::vector<int>&sizes,const std::vector<std::string>&bases,const RealMatrix&C,const std::vector<std::uint64_t>&seeds,const EnergyMCOptions&o,const ParallelContext&p){if(seeds.empty())throw std::invalid_argument("validation seeds must be nonempty");ValidationSummary out;for(int L:sizes){std::vector<double>vals,vars,vscores,accs;std::uint64_t count=0;for(auto seed:seeds){auto x=law_values(kind,L,bases,C,nullptr);auto r=evaluate_energy_only(kind,L,x,seed,o,p);vals.push_back(r.E_per_site);vars.push_back(r.variance);vscores.push_back(r.vscore);accs.push_back(r.acceptance);count+=r.samples;}EnergyEstimate r;r.L=L;r.N=n_sites(kind,L);r.samples=count;r.E_per_site=std::accumulate(vals.begin(),vals.end(),0.0)/vals.size();r.E_per_site_sem=vals.size()>1?sem(vals):0.0;r.variance=std::accumulate(vars.begin(),vars.end(),0.0)/vars.size();r.vscore=std::accumulate(vscores.begin(),vscores.end(),0.0)/vscores.size();r.acceptance=std::accumulate(accs.begin(),accs.end(),0.0)/accs.size();out.per_size.push_back(r);}for(auto&r:out.per_size)out.mean_E_per_site+=r.E_per_site;out.mean_E_per_site/=out.per_size.size();double ss=0;for(auto&r:out.per_size)ss+=r.E_per_site_sem*r.E_per_site_sem;out.propagated_sem=std::sqrt(ss)/out.per_size.size();return out;}

FoundationResult optimize_foundation(ModelKind kind,const std::vector<int>&sizes,const std::vector<std::string>&bases,const RealMatrix&initial_raw,const BoolMatrix&mask,const FoundationOptions&o,const ParallelContext&p){const auto&meta=model_metadata(kind);if(sizes.empty()||bases.empty())throw std::invalid_argument("foundation sizes/bases must be nonempty");if(initial_raw.size()!=meta.param_names.size()||mask.size()!=meta.param_names.size())throw std::invalid_argument("foundation parameter dimension mismatch");int nactive=0;for(std::size_t q=0;q<mask.size();++q){if(mask[q].size()!=bases.size()||initial_raw[q].size()!=bases.size())throw std::invalid_argument("foundation coefficient/mask column mismatch");for(int z:mask[q])nactive+=z?1:0;}if(!nactive)throw std::invalid_argument("train mask freezes every coefficient");auto tr=fit_parameter_basis_transform(bases,sizes,meta.param_names,mask,kind,o.basis_transform);auto C=tr.coeff_from_raw(initial_raw);std::vector<std::pair<std::size_t,std::size_t>>active;for(std::size_t q=0;q<mask.size();++q)for(std::size_t k=0;k<bases.size();++k)if(mask[q][k])active.push_back({q,k});std::vector<std::vector<std::int8_t>>persistent(sizes.size());std::mt19937_64 init_rng(o.seed+7919ull*p.rank);std::vector<double>hcand=o.adaptive_hrel_list.empty()?std::vector<double>{o.hrel}:o.adaptive_hrel_list;for(double h:hcand)if(!(std::isfinite(h)&&h>0))throw std::invalid_argument("adaptive hrel values must be positive finite");
    std::ofstream hist,diagf,cosf;if(p.rank==0&&!o.output_dir.empty()){std::filesystem::create_directories(o.output_dir);hist.open(std::filesystem::path(o.output_dir)/"history.csv");hist<<"iter,mean_train_E_per_site,total_gradient_norm,total_update_norm,applied_update_norm,sr_metric_condition,selected_hrel,adaptive_fd_update_skipped,trust_scale,max_physical_step";for(auto [pp,k]:active)hist<<','<<meta.param_names[pp]<<"__"<<tr.labels_by_param[pp][k];hist<<'\n';diagf.open(std::filesystem::path(o.output_dir)/"sr_diagnostics.csv");diagf<<"iter,L,train_E_per_site,grad_norm,metric_trace,metric_fro_norm,sr_contrib_norm,sr_contrib_fraction,sr_contrib_cos_total\n";cosf.open(std::filesystem::path(o.output_dir)/"gradient_cosines.csv");cosf<<"iter,L1,L2,cosine\n";}
    FoundationResult result;result.bases=bases;result.train_mask=mask;result.transform=tr;result.n_trainable_coefficients=nactive;result.best_mean_E_per_site=std::numeric_limits<double>::infinity();
    for(int it=1;it<=o.niter;++it){
        struct SizeH { double E=0,acc=0; std::vector<SRResult> h; };
        std::vector<SizeH> per(sizes.size());
        for(std::size_t q=0;q<sizes.size();++q){int L=sizes[q];auto Bp=tr.parameter_matrix(L,n_sites(kind,L));auto x=law_values(kind,L,bases,C,&tr);auto model=build_model(kind,L,x);auto JB=jastrow_basis(kind,L);std::vector<std::vector<CMatrix>>dsets;for(double h:hcand)dsets.push_back(finite_difference_dF(kind,L,x,h));auto walker=make_walker(model,init_rng,persistent[q].empty()?nullptr:&persistent[q]);SamplerOptions so;so.global_proposal_probability=o.global_prob;so.refresh_every_accepted=o.refresh;Sampler sampler(model,std::move(walker),o.seed+1009ull*it+104729ull*q+65537ull*p.rank,so);sampler.sweeps(it==1?o.initial_therm_sweeps:o.retherm_sweeps);std::uint64_t local_target=0;for(std::uint64_t k=std::uint64_t(p.rank);k<o.nsamp;k+=std::uint64_t(p.size))++local_target;std::vector<SRAccumulator>sr;for(std::size_t h=0;h<hcand.size();++h)sr.emplace_back(active.size());EvaluationAccumulator en;for(std::uint64_t s=0;s<local_target;++s){sampler.sweeps(o.stride_sweeps);Complex E=sampler.walker().energy()/double(model.nsite);en.add(E,0,0,0);for(std::size_t hh=0;hh<hcand.size();++hh){auto Ophys=log_derivatives(kind,L,sampler.walker(),dsets[hh],JB);std::vector<Complex>Oc(active.size());for(std::size_t a=0;a<active.size();++a){auto [pp,k]=active[a];Oc[a]=Ophys[pp]*Bp[pp][k];}sr[hh].add(E,Oc);}}persistent[q]=sampler.walker().spins();per[q].E=global_allreduce(en).finalize(model.nsite).mean_energy.real();per[q].acc=double(sum_u64(sampler.accepted()))/std::max<std::uint64_t>(1,sum_u64(sampler.proposals()));for(auto&z:sr)per[q].h.push_back(global_allreduce(z).finalize());}
        std::size_t chosen=0;bool found=false,skip=false;double chosen_cond=std::numeric_limits<double>::infinity();std::vector<double>chosenS,choseng;std::vector<std::vector<double>>sizeg;for(std::size_t hh=0;hh<hcand.size();++hh){std::vector<double>S(active.size()*active.size(),0),g(active.size(),0);for(auto&z:per){for(std::size_t i=0;i<S.size();++i)S[i]+=z.h[hh].S[i]/per.size();for(std::size_t i=0;i<g.size();++i)g[i]+=z.h[hh].g[i]/per.size();}auto [reg,cond]=regularize(S,active.size(),o.diag);double gn=norm(g);bool ok=std::isfinite(cond)&&std::isfinite(gn)&&(o.adaptive_hrel_list.empty()||(cond<=o.adaptive_condition_max&&gn<=o.adaptive_gradient_max));if(ok){chosen=hh;chosen_cond=cond;chosenS=S;choseng=g;found=true;break;}if(cond<chosen_cond){chosen=hh;chosen_cond=cond;chosenS=S;choseng=g;}}
        if(!found&&!o.adaptive_hrel_list.empty()) skip=true;
        auto [reg,cond2]=regularize(chosenS,active.size(),o.diag);
        chosen_cond=cond2;
        std::vector<double>d(active.size(),0);
        if(!skip){
            auto rhs=choseng;
            for(double&z:rhs) z=-z;
            d=solve_real(reg,rhs,active.size());
        }
        std::vector<double>step=d;
        for(double&z:step) z*=o.eta;
        double unscaled_max=0;
        for(int L:sizes){
            auto Bp=tr.parameter_matrix(L,n_sites(kind,L));
            std::vector<double>dx(meta.param_names.size(),0);
            for(std::size_t a=0;a<active.size();++a){
                auto [pp,k]=active[a];
                dx[pp]+=step[a]*Bp[pp][k];
            }
            unscaled_max=std::max(unscaled_max,norm(dx));
        }
        double trust_scale=1;
        if(o.trust_radius>0&&unscaled_max>o.trust_radius&&unscaled_max>1e-30)
            trust_scale=o.trust_radius/unscaled_max;
        for(double&z:step) z*=trust_scale;
        double max_phys=unscaled_max*trust_scale;
        if(p.rank==0){
            for(std::size_t a=0;a<active.size();++a){
                auto [pp,k]=active[a];
                C[pp][k]+=step[a];
            }
        }
        bcast_matrix(C,p);
        double Emean=0;for(auto&z:per)Emean+=z.E/per.size();result.last_mean_train_E_per_site=Emean;result.last_sr_condition=chosen_cond;result.last_selected_hrel=hcand[chosen];result.last_adaptive_update_skipped=skip;
        // Per-size diagnostics and SR contributions using the common regularized metric.
        std::vector<std::vector<double>>gsize(per.size());for(std::size_t q=0;q<per.size();++q)gsize[q]=per[q].h[chosen].g;
        if(p.rank==0){if(hist){hist<<std::setprecision(17)<<it<<','<<Emean<<','<<norm(choseng)<<','<<norm(d)<<','<<norm(step)<<','<<chosen_cond<<','<<hcand[chosen]<<','<<(skip?1:0)<<','<<trust_scale<<','<<max_phys;for(auto [pp,k]:active)hist<<','<<C[pp][k];hist<<'\n';hist.flush();}
            for(std::size_t q=0;q<per.size();++q){std::vector<double>rhs=gsize[q];for(double&z:rhs)z=-z/double(per.size());std::vector<double>dc(active.size(),0);if(!skip)dc=solve_real(reg,rhs,active.size());double trace=0,fro=0;for(std::size_t i=0;i<active.size();++i){trace+=per[q].h[chosen].S[i*active.size()+i];for(std::size_t j=0;j<active.size();++j){double z=per[q].h[chosen].S[i*active.size()+j];fro+=z*z;}}double total2=0,proj=0;for(std::size_t i=0;i<d.size();++i){total2+=d[i]*d[i];proj+=dc[i]*d[i];}if(diagf)diagf<<std::setprecision(17)<<it<<','<<sizes[q]<<','<<per[q].E<<','<<norm(gsize[q])<<','<<trace<<','<<std::sqrt(fro)<<','<<norm(dc)<<','<<(total2>1e-30?proj/total2:std::numeric_limits<double>::quiet_NaN())<<','<<cosine(dc,d)<<'\n';}
            for(std::size_t i=0;i<sizes.size();++i){
                for(std::size_t j=i+1;j<sizes.size();++j){
                    if(cosf) cosf<<it<<','<<sizes[i]<<','<<sizes[j]<<','<<cosine(gsize[i],gsize[j])<<'\n';
                }
            }
            if(diagf) diagf.flush();
            if(cosf) cosf.flush();
            std::cout<<"foundation iter="<<it<<" mean E/N="<<std::setprecision(12)<<Emean
                     <<" grad="<<norm(choseng)<<" hrel="<<hcand[chosen]
                     <<" cond="<<chosen_cond<<(skip?" SKIP":"")<<"\n";
        }
        bool checkpoint=(it==1||it==o.niter||(o.validate_every>0&&it%o.validate_every==0));if(checkpoint){auto raw=tr.coeff_to_raw(C);auto val=validate_raw_law_energy(kind,sizes,bases,raw,o.checkpoint_seeds,o.checkpoint_mc,p);if(p.rank==0&&val.mean_E_per_site<result.best_mean_E_per_site){result.best_mean_E_per_site=val.mean_E_per_site;result.best_iter=it;result.best_coeff_internal=C;result.best_coeff_raw=raw;}
#ifdef VMC_HAVE_MPI
double best=result.best_mean_E_per_site;MPI_Bcast(&best,1,MPI_DOUBLE,0,MPI_COMM_WORLD);int bi=result.best_iter;MPI_Bcast(&bi,1,MPI_INT,0,MPI_COMM_WORLD);result.best_mean_E_per_site=best;result.best_iter=bi;
#endif
        }}
    result.last_coeff_internal=C;result.last_coeff_raw=tr.coeff_to_raw(C);if(result.best_coeff_raw.empty()){result.best_iter=o.niter;result.best_mean_E_per_site=result.last_mean_train_E_per_site;result.best_coeff_internal=C;result.best_coeff_raw=result.last_coeff_raw;}
#ifdef VMC_HAVE_MPI
if(p.rank!=0){result.best_coeff_internal=C;result.best_coeff_raw=result.last_coeff_raw;}bcast_matrix(result.best_coeff_internal,p);bcast_matrix(result.best_coeff_raw,p);
#endif
    if(p.rank==0&&!o.output_dir.empty()){std::ofstream f(std::filesystem::path(o.output_dir)/"last_coeff.csv");f<<"parameter";for(auto&b:bases)f<<','<<b;f<<'\n';for(std::size_t pp=0;pp<meta.param_names.size();++pp){f<<meta.param_names[pp];for(double z:result.last_coeff_raw[pp])f<<','<<std::setprecision(17)<<z;f<<'\n';}std::ofstream b(std::filesystem::path(o.output_dir)/"best.json");b<<"{\n  \"model\": \""<<meta.name<<"\",\n  \"sizes\": [";for(std::size_t i=0;i<sizes.size();++i){if(i)b<<',';b<<sizes[i];}b<<"],\n  \"bases\": "<<string_array_json(bases)<<",\n  \"basis_transform_mode\": \""<<o.basis_transform<<"\",\n  \"train_mask\": "<<mask_json(mask)<<",\n  \"n_trainable_coefficients\": "<<nactive<<",\n  \"best_iter\": "<<result.best_iter<<",\n  \"best_mean_E_per_site\": "<<std::setprecision(17)<<result.best_mean_E_per_site<<",\n  \"best_coeff\": "<<matrix_json(result.best_coeff_raw)<<",\n  \"last_coeff\": "<<matrix_json(result.last_coeff_raw)<<",\n  \"best_coeff_internal\": "<<matrix_json(result.best_coeff_internal)<<",\n  \"last_coeff_internal\": "<<matrix_json(result.last_coeff_internal)<<"\n}\n";}
    return result;}
}
