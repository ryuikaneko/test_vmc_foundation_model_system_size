#include "vmc/bethe.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace vmc {
namespace {
constexpr double pi=3.141592653589793238462643383279502884;
std::vector<double> numbers(int L){if(L<4||L%2)throw std::invalid_argument("Bethe helper requires even L>=4");int M=L/2;std::vector<double>I;I.reserve(M);if(M%2==0){double a=-M/2.0+.5;for(int k=0;k<M;++k)I.push_back(a+k);}else{double a=-(M-1)/2.0;for(int k=0;k<M;++k)I.push_back(a+k);}return I;}
double theta(double n,double x){return 2*std::atan(2*x/n);}double kernel(double n,double x){return 4*n/(n*n+4*x*x);}
std::vector<double> residual(int L,const std::vector<double>&I,const std::vector<double>&lam){std::size_t M=lam.size();std::vector<double>f(M);for(std::size_t j=0;j<M;++j){double s=0;for(std::size_t k=0;k<M;++k)if(k!=j)s+=theta(2,lam[j]-lam[k]);f[j]=L*theta(1,lam[j])-s-2*pi*I[j];}return f;}
std::vector<double> gaudin(int L,const std::vector<double>&lam){std::size_t M=lam.size();std::vector<double>G(M*M);for(std::size_t j=0;j<M;++j){double sum=0;for(std::size_t k=0;k<M;++k)if(k!=j){double z=kernel(2,lam[j]-lam[k]);G[j*M+k]=z;sum+=z;}G[j*M+j]=L*kernel(1,lam[j])-sum;}return G;}
std::vector<double> solve(std::vector<double>A,std::vector<double>b,std::size_t n){for(std::size_t c=0;c<n;++c){std::size_t piv=c;double best=std::abs(A[c*n+c]);for(std::size_t r=c+1;r<n;++r)if(std::abs(A[r*n+c])>best){best=std::abs(A[r*n+c]);piv=r;}if(best<1e-15)throw std::runtime_error("singular Gaudin matrix");if(piv!=c){for(std::size_t j=c;j<n;++j)std::swap(A[c*n+j],A[piv*n+j]);std::swap(b[c],b[piv]);}double d=A[c*n+c];for(std::size_t j=c;j<n;++j)A[c*n+j]/=d;b[c]/=d;for(std::size_t r=0;r<n;++r){if(r==c)continue;double q=A[r*n+c];for(std::size_t j=c;j<n;++j)A[r*n+j]-=q*A[c*n+j];b[r]-=q*b[c];}}return b;}
double maxabs(const std::vector<double>&x){double m=0;for(double z:x)m=std::max(m,std::abs(z));return m;}
}
BetheGroundState solve_bethe_ground_state(int L,double tol,int max_iter,int max_backtrack){auto I=numbers(L);std::vector<double>lam(I.size());for(std::size_t j=0;j<I.size();++j)lam[j]=.5*std::tan(pi*I[j]/L);int it=0;double last=std::numeric_limits<double>::infinity();for(it=1;it<=max_iter;++it){auto f=residual(L,I,lam);double norm=maxabs(f);last=norm;if(norm<=tol)break;auto step=solve(gaudin(L,lam),f,lam.size());double alpha=1;bool accepted=false;for(int bt=0;bt<max_backtrack;++bt){auto trial=lam;for(std::size_t j=0;j<lam.size();++j)trial[j]-=alpha*step[j];if(maxabs(residual(L,I,trial))<norm){lam=std::move(trial);accepted=true;break;}alpha*=.5;}if(!accepted){if(norm<=10*tol)break;throw std::runtime_error("Bethe Newton line search stalled");}}if(it>max_iter)throw std::runtime_error("Bethe equations did not converge; residual="+std::to_string(last));double res=maxabs(residual(L,I,lam)),E=L/4.0;for(double x:lam)E-=1.0/(2*(x*x+.25));return {L,E,E/L,res,it,lam,I};}
}
