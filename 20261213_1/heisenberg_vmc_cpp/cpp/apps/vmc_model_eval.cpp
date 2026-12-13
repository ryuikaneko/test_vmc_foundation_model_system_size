#include "vmc/model_factory.hpp"
#include "vmc/physics.hpp"
#include "vmc/pfaffian.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<double> parse_d(const std::string&s){std::vector<double>v;std::stringstream ss(s);std::string t;while(std::getline(ss,t,','))v.push_back(std::stod(t));return v;}
static std::vector<std::int8_t> parse_s(const std::string&s){std::vector<std::int8_t>v;std::stringstream ss(s);std::string t;while(std::getline(ss,t,','))v.push_back(std::int8_t(std::stoi(t)));return v;}
int main(int argc,char**argv){try{if(argc!=5){std::cerr<<"usage: vmc_model_eval MODEL L PARAMS SPINS\n";return 2;}auto kind=vmc::parse_model_kind(argv[1]);int L=std::stoi(argv[2]);auto p=parse_d(argv[3]);auto sp=parse_s(argv[4]);auto m=vmc::build_model(kind,L,p);auto r=vmc::refresh_log_state(m.F,sp);auto h=vmc::jastrow_field(m,sp);auto E=vmc::local_energy(m,r.Ainv,r.G,r.orb,sp,h);auto o=vmc::observables_exact(m,r.Ainv,r.G,r.orb,sp,h);std::cout<<std::setprecision(17)<<"{\"E\":["<<E.real()<<','<<E.imag()<<"],\"Mz2\":"<<o.Mz2*m.mz2_scale<<",\"SQ\":["<<o.SQ.real()<<','<<o.SQ.imag()<<"],\"S2\":["<<o.S2.real()<<','<<o.S2.imag()<<"]}\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
