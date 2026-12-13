#include "vmc/streaming.hpp"
#include <cmath>
#include <iostream>
int main(){vmc::SRAccumulator a(2);a.add({1.0,0.5},{{1.0,0.0},{0.0,1.0}});a.add({3.0,-0.5},{{2.0,0.0},{0.0,2.0}});auto r=a.finalize();if(r.count!=2)return 1;if(std::abs(r.mean_energy-vmc::Complex(2.0,0.0))>1e-14)return 2;if(std::abs(r.S[0]-0.25)>1e-14)return 3;if(std::abs(r.S[3]-0.25)>1e-14)return 4;if(std::abs(r.g[0]-1.0)>1e-14)return 5;if(std::abs(r.g[1]+0.5)>1e-14)return 6;std::cout<<"PASS streaming\n";}
