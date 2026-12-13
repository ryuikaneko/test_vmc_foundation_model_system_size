#include "vmc/fixture_io.hpp"
#include "vmc/model_factory.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static double max_vdiff(const vmc::ModelState&a,const vmc::ModelState&b){double d=0;for(std::size_t i=0;i<a.V.size();++i)d=std::max(d,std::abs(a.V[i]-b.V[i]));return d;}
static int check(const std::string& path,vmc::ModelKind k,int L,const std::vector<double>&p,double tolF){auto f=vmc::read_golden_fixture(path);auto m=vmc::build_model(k,L,p);double df=vmc::max_abs_diff(f.model.F,m.F),dv=max_vdiff(f.model,m);if(df>tolF||dv>2e-9||f.model.bonds.size()!=m.bonds.size()||std::abs(f.model.beta-m.beta)>2e-9||f.model.triplets.size()!=m.triplets.size()){std::cerr<<path<<" df="<<df<<" dv="<<dv<<" bonds "<<f.model.bonds.size()<<"/"<<m.bonds.size()<<" beta "<<f.model.beta<<"/"<<m.beta<<" trip "<<f.model.triplets.size()<<"/"<<m.triplets.size()<<"\n";return 1;}std::cout<<"PASS model "<<path<<" df="<<df<<" dv="<<dv<<"\n";return 0;}
int main(int argc,char**argv){if(argc!=4){std::cerr<<"usage: test_model_factory chain.fixture square.fixture triangular.fixture\n";return 2;}int rc=0;rc|=check(argv[1],vmc::ModelKind::Chain,8,{.12,-.25,-.05},2e-8);rc|=check(argv[2],vmc::ModelKind::Square,4,{.20,.30,-.05},2e-8);rc|=check(argv[3],vmc::ModelKind::Triangular,2,{.25,.15,-.08,-.03,.20},5e-8);return rc;}
