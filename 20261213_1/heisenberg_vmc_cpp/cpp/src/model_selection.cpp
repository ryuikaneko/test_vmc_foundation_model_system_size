#include "vmc/model_selection.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>

namespace vmc {
namespace {
void combinations_rec(const std::vector<std::string>&lib,std::size_t want,std::size_t start,std::vector<std::string>&cur,std::vector<std::vector<std::string>>&out){
    if(cur.size()==want){out.push_back(cur);return;}
    for(std::size_t i=start;i<lib.size();++i){cur.push_back(lib[i]);combinations_rec(lib,want,i+1,cur,out);cur.pop_back();}
}
std::tuple<int,int,int,int,std::vector<std::string>,std::string> complexity_key(const SelectionRecord&r){return {r.n_trainable_coefficients,r.n_nonconstant_trainable_coefficients,r.n_parameters_without_constant,int(r.bases.size()),r.bases,r.name};}
std::string mask_key(const BoolMatrix&m){std::string s;for(auto&r:m){for(int z:r)s.push_back(z?'1':'0');s.push_back(';');}return s;}
}

std::vector<std::vector<std::string>> generate_global_basis_candidates(const std::vector<std::string>&library,std::size_t max_terms){auto lib=normalize_basis_library(library);if(max_terms==0||max_terms>lib.size())max_terms=lib.size();std::vector<std::vector<std::string>>out;std::vector<std::string>cur;for(std::size_t n=1;n<=max_terms;++n)combinations_rec(lib,n,0,cur,out);return out;}
BoolMatrix full_constant_mask(std::size_t nparam,const std::vector<std::string>&bases){auto it=std::find(bases.begin(),bases.end(),"1");if(it==bases.end())throw std::invalid_argument("constant start requires basis 1");BoolMatrix m(nparam,std::vector<int>(bases.size(),0));std::size_t k=std::size_t(it-bases.begin());for(auto&r:m)r[k]=1;return m;}

std::vector<MaskMove> parameterwise_stepwise_moves(const std::vector<std::string>&params,const std::vector<std::string>&bases,const BoolMatrix&mask){if(mask.size()!=params.size())throw std::invalid_argument("current mask row mismatch");for(auto&r:mask)if(r.size()!=bases.size())throw std::invalid_argument("current mask column mismatch");for(auto&r:mask)if(std::count(r.begin(),r.end(),1)==0)throw std::invalid_argument("each parameter must have at least one active basis");std::vector<MaskMove>moves;std::set<std::string>seen;auto add=[&](MaskMove mv){auto k=mask_key(mv.mask);if(k==mask_key(mask)||seen.count(k))return;seen.insert(k);moves.push_back(std::move(mv));};for(std::size_t p=0;p<params.size();++p){std::vector<std::size_t>a,z;for(std::size_t k=0;k<bases.size();++k)(mask[p][k]?a:z).push_back(k);for(auto k:z){auto m=mask;m[p][k]=1;add({"add__"+params[p]+"__"+bases[k],"add",params[p],"",bases[k],m});}for(auto old:a)for(auto nw:z){auto m=mask;m[p][old]=0;m[p][nw]=1;add({"swap__"+params[p]+"__"+bases[old]+"__to__"+bases[nw],"swap",params[p],bases[old],bases[nw],m});}if(a.size()>1)for(auto old:a){auto m=mask;m[p][old]=0;add({"drop__"+params[p]+"__"+bases[old],"drop",params[p],bases[old],"",m});}}return moves;}

std::string candidate_id(const std::vector<std::string>&bases,const BoolMatrix*mask){std::ostringstream o;if(!mask){o<<"basis";for(auto&b:bases)o<<"__"<<b;return o.str();}o<<"mask";for(std::size_t p=0;p<mask->size();++p){o<<"__p"<<p<<'-';bool first=true;for(std::size_t k=0;k<bases.size();++k)if((*mask)[p][k]){if(!first)o<<'.';o<<bases[k];first=false;}}return o.str();}
std::vector<std::string> active_union(const std::vector<std::string>&full,const BoolMatrix&mask){std::vector<std::string>out;for(std::size_t k=0;k<full.size();++k){bool any=false;for(auto&r:mask)if(r[k]){any=true;break;}if(any)out.push_back(full[k]);}return out;}
BoolMatrix restrict_mask(const std::vector<std::string>&full,const BoolMatrix&m,const std::vector<std::string>&active){BoolMatrix out(m.size(),std::vector<int>(active.size(),0));for(std::size_t k=0;k<active.size();++k){auto it=std::find(full.begin(),full.end(),active[k]);if(it==full.end())throw std::invalid_argument("active basis not in full basis");std::size_t j=std::size_t(it-full.begin());for(std::size_t p=0;p<m.size();++p)out[p][k]=m[p][j];}return out;}

bool within_selection_band(const SelectionRecord&r,const SelectionRecord&best,double sigma){double dm=r.validation_mean_E_per_site-best.validation_mean_E_per_site;double tol=(std::isfinite(r.validation_sem)&&std::isfinite(best.validation_sem))?sigma*std::sqrt(r.validation_sem*r.validation_sem+best.validation_sem*best.validation_sem):1e-12;return dm<=tol;}
const SelectionRecord& numerical_best(const std::vector<SelectionRecord>&records){if(records.empty())throw std::invalid_argument("no model-selection records");auto it=std::min_element(records.begin(),records.end(),[](auto&a,auto&b){return a.validation_mean_E_per_site<b.validation_mean_E_per_site;});return *it;}
const SelectionRecord& choose_simplest_within_error(const std::vector<SelectionRecord>&records,double sigma,std::vector<std::size_t>*eligible_indices,std::size_t*best_index){if(records.empty())throw std::invalid_argument("no model-selection records");std::size_t bi=0;for(std::size_t i=1;i<records.size();++i)if(records[i].validation_mean_E_per_site<records[bi].validation_mean_E_per_site)bi=i;if(best_index)*best_index=bi;std::vector<std::size_t>elig;for(std::size_t i=0;i<records.size();++i)if(within_selection_band(records[i],records[bi],sigma))elig.push_back(i);if(eligible_indices)*eligible_indices=elig;std::size_t ci=elig.front();for(auto i:elig)if(complexity_key(records[i])<complexity_key(records[ci]))ci=i;return records[ci];}
}
