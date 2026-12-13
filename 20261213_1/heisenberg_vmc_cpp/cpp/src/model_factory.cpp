#include "vmc/model_factory.hpp"
#include "vmc/linalg.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace vmc {
namespace {
constexpr double EPS=1e-13;
double pi(){return std::acos(-1.0);}

CMatrix antisym(CMatrix a){
    if(a.rows()!=a.cols()) throw std::invalid_argument("antisym square");
    for(std::size_t i=0;i<a.rows();++i){a(i,i)=0.0;for(std::size_t j=i+1;j<a.cols();++j){Complex z=0.5*(a(i,j)-a(j,i));a(i,j)=z;a(j,i)=-z;}}
    return a;
}
CMatrix herm(CMatrix a){
    if(a.rows()!=a.cols()) throw std::invalid_argument("herm square");
    for(std::size_t i=0;i<a.rows();++i){a(i,i)=a(i,i).real();for(std::size_t j=i+1;j<a.cols();++j){Complex z=0.5*(a(i,j)+std::conj(a(j,i)));a(i,j)=z;a(j,i)=std::conj(z);}}
    return a;
}
void normalize_max(CMatrix& a){double mx=0.0;for(auto z:a.data())mx=std::max(mx,std::abs(z));if(mx>0)for(auto&z:a.data())z/=mx;}

CMatrix thouless_from_h_delta(const CMatrix& hin,const CMatrix& din,double rcond=1e-11,bool normalize=true){
    CMatrix h=herm(hin),d=antisym(din);const std::size_t M=h.rows();
    if(h.cols()!=M||d.rows()!=M||d.cols()!=M)throw std::invalid_argument("BdG shape mismatch");
    CMatrix HB(2*M,2*M);
    for(std::size_t i=0;i<M;++i)for(std::size_t j=0;j<M;++j){
        HB(i,j)=h(i,j);HB(i,M+j)=d(i,j);HB(M+i,j)=std::conj(d(j,i));HB(M+i,M+j)=-h(j,i);
    }
    HB=herm(std::move(HB));auto er=hermitian_eigh(HB);const CMatrix& ev=er.eigenvectors;
    CMatrix A(M,M),B(M,M);
    for(std::size_t r=0;r<M;++r)for(std::size_t c=0;c<M;++c){
        const std::size_t col=M+r;
        A(r,c)=std::conj(ev(c,col));
        B(r,c)=-std::conj(ev(M+c,col));
    }
    CMatrix Z=least_squares_solve(A,B,rcond);Z=antisym(std::move(Z));if(normalize)normalize_max(Z);return Z;
}

// ---------- chain ----------
int chain_neg_index(int n,int L,double phi){int shift=std::abs(phi)<1e-12?0:1;int x=(-n-shift)%L;if(x<0)x+=L;return x;}
void chain_momentum_blocks(int L,double phi,double mu,double maf,double d0,double d1,double d2,double d3,
                           std::vector<double>& k,CMatrix& hk,CMatrix& Dk){
    k.resize(std::size_t(L));const int M=2*L;hk=CMatrix(M,M);Dk=CMatrix(M,M);
    for(int n=0;n<L;++n){k[std::size_t(n)]=(2*pi()*n+phi)/L;double xi=-2*std::cos(k[std::size_t(n)])-mu;hk(2*n,2*n)=xi;hk(2*n+1,2*n+1)=xi;}
    for(int n=0;n<L/2;++n){int q=n+L/2;hk(2*n,2*q)+=maf;hk(2*q,2*n)+=maf;hk(2*n+1,2*q+1)-=maf;hk(2*q+1,2*n+1)-=maf;}
    for(int n=0;n<L;++n){int nb=chain_neg_index(n,L,phi);int a=2*n,b=2*nb+1;double de=d0+d1*std::cos(k[n])+d2*std::cos(2*k[n])+d3*std::cos(3*k[n]);Dk(a,b)+=de;Dk(b,a)-=de;}
    Dk=antisym(std::move(Dk));
}
CMatrix chain_zk_block(int /*L*/,double /*phi*/,const CMatrix& hk,const CMatrix& Dk){
    const std::size_t M=hk.rows();
    CMatrix HB(2*M,2*M);
    for(std::size_t i=0;i<M;++i){
        for(std::size_t j=0;j<M;++j){
            HB(i,j)=hk(i,j);
            HB(i,M+j)=Dk(i,j);
            HB(M+i,j)=std::conj(Dk(j,i));
            HB(M+i,M+j)=-hk(j,i);
        }
    }
    HB=herm(std::move(HB));
    const std::size_t n2=2*M;std::vector<char> seen(n2,0);CMatrix Zk(M,M);
    for(std::size_t root=0;root<n2;++root){if(seen[root])continue;std::vector<std::size_t> stack{root},comp;seen[root]=1;
        while(!stack.empty()){auto i=stack.back();stack.pop_back();comp.push_back(i);for(std::size_t j=0;j<n2;++j){if(seen[j])continue;if(std::abs(HB(i,j))>EPS||std::abs(HB(j,i))>EPS){seen[j]=1;stack.push_back(j);}}}
        std::sort(comp.begin(),comp.end());CMatrix Hc(comp.size(),comp.size());for(std::size_t i=0;i<comp.size();++i)for(std::size_t j=0;j<comp.size();++j)Hc(i,j)=HB(comp[i],comp[j]);
        if(comp.size()%2) return thouless_from_h_delta(hk,Dk,1e-12,false);
        const std::size_t r=comp.size()/2;auto er=hermitian_eigh(Hc);std::vector<std::size_t> prow,hrow,pidx,hidx;
        for(std::size_t rr=0;rr<comp.size();++rr){if(comp[rr]<M){prow.push_back(rr);pidx.push_back(comp[rr]);}else{hrow.push_back(rr);hidx.push_back(comp[rr]-M);}}
        if(prow.size()!=r||hrow.size()!=r)return thouless_from_h_delta(hk,Dk,1e-12,false);
        CMatrix A(r,r),B(r,r);for(std::size_t rr=0;rr<r;++rr)for(std::size_t cc=0;cc<r;++cc){std::size_t col=r+rr;A(rr,cc)=std::conj(er.eigenvectors(prow[cc],col));B(rr,cc)=-std::conj(er.eigenvectors(hrow[cc],col));}
        CMatrix z=least_squares_solve(A,B,1e-12);for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<r;++j)Zk(pidx[i],hidx[j])=z(i,j);
    }
    return antisym(std::move(Zk));
}
CMatrix chain_momentum_to_real(int L,const std::vector<double>& k,const CMatrix& Zk){
    const int M=2*L;CMatrix Z(M,M);std::vector<Complex> ph(std::size_t(L)*L);double norm=1.0/std::sqrt(double(L));
    for(int i=0;i<L;++i)for(int n=0;n<L;++n)ph[std::size_t(i)*L+n]=std::exp(Complex(0,k[n]*i))*norm;
    for(int a=0;a<M;++a)for(int b=0;b<M;++b){Complex z=Zk(a,b);if(std::abs(z)<1e-14)continue;int n=a/2,sa=a&1,m=b/2,sb=b&1;for(int i=0;i<L;++i){Complex li=ph[std::size_t(i)*L+n]*z;for(int j=0;j<L;++j)Z(2*i+sa,2*j+sb)+=li*ph[std::size_t(j)*L+m];}}
    const double r[2][2]={{1/std::sqrt(2.0),-1/std::sqrt(2.0)},{1/std::sqrt(2.0),1/std::sqrt(2.0)}};CMatrix out(M,M);
    for(int i=0;i<L;++i)for(int j=0;j<L;++j)for(int a=0;a<2;++a)for(int b=0;b<2;++b){Complex s=0;for(int u=0;u<2;++u)for(int v=0;v<2;++v)s+=r[a][u]*Z(2*i+u,2*j+v)*r[b][v];out(2*i+a,2*j+b)=s;}
    out=antisym(std::move(out));normalize_max(out);return out;
}
CMatrix chain_build_F(int L,double d3,double mxy){
    const double phi=pi();std::vector<double> k;CMatrix hk,Dk;chain_momentum_blocks(L,phi,0.0,mxy,1e-7,0,0,d3,k,hk,Dk);
    CMatrix Zk=(L%4==2)?thouless_from_h_delta(hk,Dk,1e-12,false):chain_zk_block(L,phi,hk,Dk);return chain_momentum_to_real(L,k,Zk);
}
CMatrix chain_jastrow(int L){CMatrix B(L,L);std::vector<double> vq(std::size_t(L),0),vr(std::size_t(L),0);for(int n=1;n<L;++n){double q=2*pi()*n/L;vq[n]=1.0/(2*std::abs(std::sin(q/2)));}for(int r=0;r<L;++r){double s=0;for(int n=0;n<L;++n)s+=vq[n]*std::cos(2*pi()*n*r/L);vr[r]=s/L;}for(int i=0;i<L;++i)for(int j=0;j<L;++j){int d=(i-j)%L;if(d<0)d+=L;B(i,j)=vr[d];}return B;}

// ---------- square ----------
int sq_site(int x,int y,int L){x%=L;y%=L;if(x<0)x+=L;if(y<0)y+=L;return y*L+x;}
double sq_seam(int x,int y,int dx,int dy,int L){double s=1.0;int xx=x+dx,yy=y+dy;if(xx<0||xx>=L)s*=1.0;if(yy<0||yy>=L)s*=-1.0;return s;}
void sq_add_hop(CMatrix& h,int L,int dx,int dy,double amp){for(int y=0;y<L;++y)for(int x=0;x<L;++x){int i=sq_site(x,y,L),j=sq_site(x+dx,y+dy,L);double a=amp*sq_seam(x,y,dx,dy,L);for(int sp=0;sp<2;++sp){h(2*i+sp,2*j+sp)+=a;h(2*j+sp,2*i+sp)+=a;}}}
void sq_add_pair(CMatrix& D,int L,int dx,int dy,double amp){for(int y=0;y<L;++y)for(int x=0;x<L;++x){int i=sq_site(x,y,L),j=sq_site(x+dx,y+dy,L);double a=amp*sq_seam(x,y,dx,dy,L);int iu=2*i,id=2*i+1,ju=2*j,jd=2*j+1;D(iu,jd)+=a;D(jd,iu)-=a;D(id,ju)-=a;D(ju,id)+=a;}}
CMatrix square_build_F(int L,double m,double dd){int N=L*L,M=2*N;CMatrix h(M,M),D(M,M);sq_add_hop(h,L,1,0,-1);sq_add_hop(h,L,0,1,-1);for(int y=0;y<L;++y)for(int x=0;x<L;++x){int i=sq_site(x,y,L);double eps=((x+y)&1)?-1.0:1.0,z=.5*m*eps;h(2*i,2*i+1)+=z;h(2*i+1,2*i)+=z;}sq_add_pair(D,L,1,0,.5*dd);sq_add_pair(D,L,0,1,-.5*dd);return thouless_from_h_delta(h,D,1e-11,true);}
CMatrix square_jastrow(int L){std::vector<double> kd(std::size_t(L)*L,0);for(int dy=0;dy<L;++dy)for(int dx=0;dx<L;++dx){double s=0;for(int qy=0;qy<L;++qy)for(int qx=0;qx<L;++qx){double lam=4-2*std::cos(2*pi()*qx/L)-2*std::cos(2*pi()*qy/L);if(lam>1e-14)s+=std::pow(lam,-.5)*std::cos(2*pi()*(qx*dx+qy*dy)/L);}kd[std::size_t(dy)*L+dx]=s/(L*L);}int N=L*L;CMatrix B(N,N);for(int y1=0;y1<L;++y1)for(int x1=0;x1<L;++x1)for(int y2=0;y2<L;++y2)for(int x2=0;x2<L;++x2){int i=sq_site(x1,y1,L),j=sq_site(x2,y2,L);if(i==j){B(i,j)=0;continue;}int dx=(x1-x2)%L,dy=(y1-y2)%L;if(dx<0)dx+=L;if(dy<0)dy+=L;B(i,j)=kd[std::size_t(dy)*L+dx];}return B;}

// ---------- triangular ----------
const std::array<std::pair<int,int>,3> TBAS={{{0,0},{1,0},{0,1}}};
const std::array<std::pair<int,int>,3> TNN={{{1,0},{0,1},{1,-1}}};
const std::array<std::pair<int,int>,6> TDIR={{{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1}}};
int mod3(int x){int a=x%3;return a<0?a+3:a;}
std::tuple<int,int,int> tri_coord_to_cell(int x,int y,int L){int a=mod3(x-y);auto [bx,by]=TBAS[std::size_t(a)];int xp=x-bx,yp=y-by;int n=(xp-yp)/3,m=(xp+2*yp)/3;m%=L;n%=L;if(m<0)m+=L;if(n<0)n+=L;return {m,n,a};}
int tri_index(int x,int y,int L){auto[m,n,a]=tri_coord_to_cell(x,y,L);return (m*L+n)*3+a;}
std::tuple<int,int,int> tri_raw_cell(int x,int y){int a=mod3(x-y);auto[bx,by]=TBAS[std::size_t(a)];int xp=x-bx,yp=y-by;int n=(xp-yp)/3,m=(xp+2*yp)/3;return {m,n,a};}
std::tuple<int,int,int> tri_target(int x,int y,int L){auto[m,n,a]=tri_raw_cell(x,y);int mm=m%L,nn=n%L;if(mm<0)mm+=L;if(nn<0)nn+=L;int w1=(m-mm)/L,w2=(n-nn)/L;return {(mm*L+nn)*3+a,w1,w2};}
double tri_wrap(int w1,int /*w2*/){return ((w1)&1)?-1.0:1.0;}
double tri_dsl(int x,int dx,int dy){if(dx==1&&dy==0)return 1;if(dx==0&&dy==1)return (x%2==0)?-1:1;if(dx==1&&dy==-1)return (x%2==0)?1:-1;throw std::runtime_error("bad tri direction");}
struct TriGeom{std::vector<std::pair<int,int>> coords;std::vector<Bond>bonds;std::vector<int>q3;};
TriGeom tri_geometry(int L){int N=3*L*L;TriGeom g;g.coords.resize(N);g.q3.resize(N);for(int m=0;m<L;++m)for(int n=0;n<L;++n){int Rx=m+2*n,Ry=m-n;for(int a=0;a<3;++a){auto[bx,by]=TBAS[a];int i=(m*L+n)*3+a;g.coords[i]={Rx+bx,Ry+by};g.q3[i]=a;}}std::set<std::pair<int,int>> bs;for(int i=0;i<N;++i){auto[x,y]=g.coords[i];for(auto[dx,dy]:TNN){int j=tri_index(x+dx,y+dy,L);if(i!=j)bs.insert({std::min(i,j),std::max(i,j)});}}for(auto[i,j]:bs)g.bonds.push_back({i,j,1});return g;}
void tri_add_pair(CMatrix&D,int i,int j,double a){int iu=2*i,id=2*i+1,ju=2*j,jd=2*j+1;D(iu,jd)+=a;D(jd,iu)-=a;D(id,ju)-=a;D(ju,id)+=a;}
CMatrix triangular_build_F(int L,double m,double d1,double d2){auto g=tri_geometry(L);int N=int(g.coords.size()),M=2*N;CMatrix h(M,M),D(M,M);for(int i=0;i<N;++i){auto[x,y]=g.coords[i];for(auto[dx,dy]:TNN){auto[j,w1,w2]=tri_target(x+dx,y+dy,L);double a=-tri_dsl(x,dx,dy)*tri_wrap(w1,w2);for(int sp=0;sp<2;++sp){h(2*i+sp,2*j+sp)+=a;h(2*j+sp,2*i+sp)+=a;}}double ph=2*pi()*mod3(x-y)/3.0;Complex z=.5*m*std::exp(Complex(0,-ph));h(2*i,2*i+1)+=z;h(2*i+1,2*i)+=std::conj(z);}double rt3=std::sqrt(3.0);std::array<double,3> amps{{d1,-.5*d1+.5*rt3*d2,-.5*d1-.5*rt3*d2}};for(int i=0;i<N;++i){auto[x,y]=g.coords[i];for(int k=0;k<3;++k){auto[dx,dy]=TNN[k];auto[j,w1,w2]=tri_target(x+dx,y+dy,L);tri_add_pair(D,i,j,amps[k]*tri_wrap(w1,w2));}}return thouless_from_h_delta(h,D,1e-10,true);}
CMatrix triangular_jastrow(int L){auto g=tri_geometry(L);int N=int(g.coords.size());CMatrix Lap(N,N);std::vector<double> deg(N,0);for(auto b:g.bonds){Lap(b.i,b.j)=-1;Lap(b.j,b.i)=-1;deg[b.i]+=1;deg[b.j]+=1;}for(int i=0;i<N;++i)Lap(i,i)=deg[i];auto er=hermitian_eigh(Lap);CMatrix B(N,N);for(int k=0;k<N;++k){double c=er.eigenvalues[k]>1e-11?std::pow(er.eigenvalues[k],-.5):0;for(int i=0;i<N;++i)for(int j=0;j<N;++j)B(i,j)+=er.eigenvectors(i,k)*c*std::conj(er.eigenvectors(j,k));}for(int i=0;i<N;++i)B(i,i)=0;for(int i=0;i<N;++i)for(int j=i+1;j<N;++j){double z=.5*(B(i,j).real()+B(j,i).real());B(i,j)=z;B(j,i)=z;}return B;}
std::vector<Triplet> triangular_triplets(int L){auto g=tri_geometry(L);std::map<std::tuple<int,int,int>,int> acc;for(int j=0;j<int(g.coords.size());++j){auto[x,y]=g.coords[j];for(int d=0;d<6;++d){auto[dx1,dy1]=TDIR[d];auto[dx2,dy2]=TDIR[(d+2)%6];auto[i,w11,w12]=tri_target(x+dx1,y+dy1,L);auto[k,w21,w22]=tri_target(x+dx2,y+dy2,L);(void)w11;(void)w12;(void)w21;(void)w22;if(i==j||k==j||i==k)continue;int a=std::min(i,k),b=std::max(i,k);acc[{a,j,b}]+=(d%2==0?1:-1);}}std::vector<Triplet> out;for(auto&kv:acc){if(kv.second){auto[a,b,c]=kv.first;out.push_back({a,b,c,kv.second});}}return out;}

struct BasisKey {ModelKind kind;int L;bool operator<(const BasisKey&o)const{return std::tie(kind,L)<std::tie(o.kind,o.L);}};
std::map<BasisKey,CMatrix> basis_cache;
}

ModelKind parse_model_kind(const std::string& name){if(name=="chain")return ModelKind::Chain;if(name=="square")return ModelKind::Square;if(name=="triangular")return ModelKind::Triangular;throw std::invalid_argument("unknown model: "+name);}
const ModelMetadata& model_metadata(ModelKind kind){static const ModelMetadata c{ModelKind::Chain,"chain",{"m_xy","delta3","gJ"},{0,1},2,-1,1.0};static const ModelMetadata s{ModelKind::Square,"square",{"m_xy","delta_d","gJ"},{0,1},2,-1,1.0};static const ModelMetadata t{ModelKind::Triangular,"triangular",{"m120","d1","d2","gJ","beta_HE"},{0,1,2},3,4,4.0};if(kind==ModelKind::Chain)return c;if(kind==ModelKind::Square)return s;return t;}
std::size_t n_sites(ModelKind kind,int L){if(kind==ModelKind::Chain)return std::size_t(L);if(kind==ModelKind::Square)return std::size_t(L)*L;return 3ull*L*L;}
CMatrix jastrow_basis(ModelKind kind,int L){BasisKey key{kind,L};auto it=basis_cache.find(key);if(it!=basis_cache.end())return it->second;CMatrix b;if(kind==ModelKind::Chain)b=chain_jastrow(L);else if(kind==ModelKind::Square)b=square_jastrow(L);else b=triangular_jastrow(L);basis_cache.emplace(key,b);return b;}

ModelState build_model(ModelKind kind,int L,const std::vector<double>& p){const auto&meta=model_metadata(kind);if(p.size()!=meta.param_names.size())throw std::invalid_argument("parameter count mismatch for "+meta.name);ModelState m;m.nsite=n_sites(kind,L);m.mz2_scale=meta.mz2_scale;CMatrix B=jastrow_basis(kind,L);double g=p[std::size_t(meta.jastrow_param_index)];m.V.resize(m.nsite*m.nsite);for(std::size_t i=0;i<m.nsite;++i)for(std::size_t j=0;j<m.nsite;++j)m.V[i*m.nsite+j]=g*B(i,j).real();
    if(kind==ModelKind::Chain){m.F=chain_build_F(L,p[1],p[0]);for(int i=0;i<L;++i){m.bonds.push_back({i,(i+1)%L,1});m.order_cos.push_back((i&1)?-1.0:1.0);m.order_sin.push_back(0);}}
    else if(kind==ModelKind::Square){m.F=square_build_F(L,p[0],p[1]);for(int y=0;y<L;++y)for(int x=0;x<L;++x){int i=sq_site(x,y,L);m.bonds.push_back({i,sq_site(x+1,y,L),1});m.bonds.push_back({i,sq_site(x,y+1,L),1});m.order_cos.resize(m.nsite);m.order_sin.resize(m.nsite);}for(int y=0;y<L;++y)for(int x=0;x<L;++x){int i=sq_site(x,y,L);m.order_cos[i]=((x+y)&1)?-1.0:1.0;}}
    else {auto gg=tri_geometry(L);m.F=triangular_build_F(L,p[0],p[1],p[2]);m.bonds=gg.bonds;m.order_cos.resize(m.nsite);m.order_sin.resize(m.nsite);for(std::size_t i=0;i<m.nsite;++i){double ang=2*pi()*gg.q3[i]/3;m.order_cos[i]=std::cos(ang);m.order_sin[i]=std::sin(ang);}m.beta=p[4];m.triplets=triangular_triplets(L);}
    m.validate();return m;}

double phase_generator(ModelKind kind,int L,const std::vector<std::int8_t>& spins){if(kind!=ModelKind::Triangular)return 0;double x=0;for(auto t:triangular_triplets(L))x+=0.125*double(t.gamma)*double(spins[t.a])*double(spins[t.b])*double(spins[t.c]);return x;}
}
