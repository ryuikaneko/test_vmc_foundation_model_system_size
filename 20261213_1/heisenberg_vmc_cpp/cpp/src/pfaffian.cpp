#include "vmc/pfaffian.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vmc {
LogPhase pfaffian_logphase(const CMatrix& ain, double pivot_tol) {
    if (ain.rows() != ain.cols()) throw std::invalid_argument("pfaffian requires square matrix");
    CMatrix A = ain;
    const std::size_t n = A.rows();
    if (n % 2) return {};
    double logabs = 0.0;
    Complex phase = 1.0;
    for (std::size_t k = 0; k + 1 < n; k += 2) {
        std::size_t piv = k + 1;
        double best = std::abs(A(k, piv));
        for (std::size_t j = k + 2; j < n; ++j) {
            const double v = std::abs(A(k, j));
            if (v > best) { best = v; piv = j; }
        }
        if (!(best >= pivot_tol) || !std::isfinite(best)) return {};
        if (piv != k + 1) {
            for (std::size_t j = 0; j < n; ++j) std::swap(A(k + 1, j), A(piv, j));
            for (std::size_t i = 0; i < n; ++i) std::swap(A(i, k + 1), A(i, piv));
            phase = -phase;
        }
        const Complex a = A(k, k + 1);
        const double aa = std::abs(a);
        if (!(aa >= pivot_tol) || !std::isfinite(aa)) return {};
        logabs += std::log(aa);
        phase *= a / aa;
        for (std::size_t i = k + 2; i < n; ++i)
            for (std::size_t j = i + 1; j < n; ++j) {
                A(i, j) -= (A(k, i) * A(k + 1, j) - A(k, j) * A(k + 1, i)) / a;
                A(j, i) = -A(i, j);
            }
    }
    const double ap = std::abs(phase);
    if (ap > 0.0) phase /= ap;
    return {logabs, phase};
}

std::vector<int> init_orbitals(const std::vector<std::int8_t>& spins) {
    std::vector<int> orb(spins.size());
    for (std::size_t i = 0; i < spins.size(); ++i) orb[i] = int(2 * i + (spins[i] > 0 ? 0 : 1));
    return orb;
}

CMatrix build_selected_matrix(const CMatrix& F, const std::vector<int>& orb) {
    CMatrix A(orb.size(), orb.size());
    for (std::size_t i = 0; i < orb.size(); ++i)
        for (std::size_t j = 0; j < orb.size(); ++j) A(i, j) = F(std::size_t(orb[i]), std::size_t(orb[j]));
    return A;
}

CMatrix build_G(const CMatrix& Ainv, const CMatrix& F, const std::vector<int>& orb) {
    CMatrix S(orb.size(), F.cols());
    for (std::size_t i = 0; i < orb.size(); ++i)
        for (std::size_t a = 0; a < F.cols(); ++a) S(i, a) = F(std::size_t(orb[i]), a);
    return multiply(Ainv, S);
}

RefreshState refresh_log_state(const CMatrix& F, const std::vector<std::int8_t>& spins) {
    auto orb = init_orbitals(spins);
    CMatrix A = build_selected_matrix(F, orb);
    LogPhase lp = pfaffian_logphase(A);
    CMatrix Ainv = inverse(A, 1e-15);
    CMatrix G = build_G(Ainv, F, orb);
    return {lp, std::move(Ainv), std::move(G), std::move(orb)};
}

int new_orbital_for_flipped_spin(int site, std::int8_t old_spin) {
    return 2 * site + (old_spin > 0 ? 1 : 0);
}

Complex pf_ratio_two_spin_flip(const CMatrix& F, const CMatrix& Ainv, const CMatrix& G,
                               const std::vector<int>& orb, const std::vector<std::int8_t>& spins,
                               int p, int q) {
    const std::size_t n = orb.size();
    const int newp = new_orbital_for_flipped_spin(p, spins.at(std::size_t(p)));
    const int newq = new_orbital_for_flipped_spin(q, spins.at(std::size_t(q)));
    const Complex val = F(std::size_t(newp), std::size_t(orb.at(std::size_t(p))));
    Complex r1 = 0.0;
    for (std::size_t j = 0; j < n; ++j) if (int(j) != p) r1 += F(std::size_t(newp), std::size_t(orb[j])) * Ainv(j, std::size_t(p));
    std::vector<Complex> x(n);
    for (std::size_t j = 0; j < n; ++j) x[j] = -G(j, std::size_t(newp)) - val * Ainv(j, std::size_t(p));
    x.at(std::size_t(p)) += 1.0;
    Complex base = 0.0, yc = 0.0, yx = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        Complex y;
        if (int(j) == q) y = 0.0;
        else if (int(j) == p) y = F(std::size_t(newq), std::size_t(newp));
        else y = F(std::size_t(newq), std::size_t(orb[j]));
        base += y * Ainv(j, std::size_t(q));
        yc += y * Ainv(j, std::size_t(p));
        yx += y * x[j];
    }
    return r1 * base + yc * x.at(std::size_t(q)) - yx * Ainv(std::size_t(q), std::size_t(p));
}

static Complex pf4(const CMatrix& A) {
    return A(0,1)*A(2,3) - A(0,2)*A(1,3) + A(0,3)*A(1,2);
}

Complex accept_two_spin_flip(const CMatrix& F, CMatrix& Ainv, CMatrix& G, std::vector<int>& orb,
                             const std::vector<std::int8_t>& spins, int p, int q) {
    const std::size_t n = orb.size(), mfull = F.rows();
    const int oldp = orb.at(std::size_t(p)), oldq = orb.at(std::size_t(q));
    const int newp = new_orbital_for_flipped_spin(p, spins.at(std::size_t(p)));
    const int newq = new_orbital_for_flipped_spin(q, spins.at(std::size_t(q)));
    CMatrix B(n,4);
    for (std::size_t i = 0; i < n; ++i) {
        const int fi = orb[i];
        const int finew = int(i)==p ? newp : (int(i)==q ? newq : fi);
        B(i,0) = F(std::size_t(finew), std::size_t(newp)) - F(std::size_t(fi), std::size_t(oldp));
        B(i,1) = F(std::size_t(finew), std::size_t(newq)) - F(std::size_t(fi), std::size_t(oldq));
    }
    B(std::size_t(p),2)=1.0; B(std::size_t(q),3)=1.0;
    const Complex w01 = -F(std::size_t(newp), std::size_t(newq)) + F(std::size_t(oldp), std::size_t(oldq));
    CMatrix Cinv(4,4);
    Cinv(0,1)=w01; Cinv(1,0)=-w01;
    Cinv(0,2)=-1.0; Cinv(2,0)=1.0;
    Cinv(1,3)=-1.0; Cinv(3,1)=1.0;
    CMatrix X = multiply(Ainv, B);
    CMatrix K = Cinv;
    for (std::size_t a=0;a<4;++a) for (std::size_t b=0;b<4;++b) {
        Complex z=0.0; for (std::size_t i=0;i<n;++i) z += B(i,a)*X(i,b); K(a,b)+=z;
    }
    const Complex ratio = pf4(K)/pf4(Cinv);
    CMatrix Kinv = inverse(K, 1e-15);
    CMatrix YR(4,mfull);
    for (std::size_t a=0;a<4;++a) for (std::size_t col=0;col<mfull;++col) {
        Complex z=0.0; for (std::size_t i=0;i<n;++i) z += B(i,a)*G(i,col); YR(a,col)=z;
    }
    CMatrix Hsmall = YR;
    for (std::size_t a=0;a<4;++a) {
        const Complex yp=-X(std::size_t(p),a), yq=-X(std::size_t(q),a);
        for (std::size_t col=0;col<mfull;++col)
            Hsmall(a,col) += yp*(F(std::size_t(newp),col)-F(std::size_t(oldp),col)) + yq*(F(std::size_t(newq),col)-F(std::size_t(oldq),col));
    }
    CMatrix Tsmall = multiply(Kinv,Hsmall);
    for (std::size_t i=0;i<n;++i) {
        const Complex aip=Ainv(i,std::size_t(p)), aiq=Ainv(i,std::size_t(q));
        for (std::size_t col=0;col<mfull;++col) {
            Complex corr=aip*(F(std::size_t(newp),col)-F(std::size_t(oldp),col))+aiq*(F(std::size_t(newq),col)-F(std::size_t(oldq),col));
            for (std::size_t a=0;a<4;++a) corr -= X(i,a)*Tsmall(a,col);
            G(i,col)+=corr;
        }
    }
    CMatrix Z = multiply(X,Kinv);
    for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) {
        Complex corr=0.0; for (std::size_t a=0;a<4;++a) corr += Z(i,a)*X(j,a); Ainv(i,j)+=corr;
    }
    for (std::size_t i=0;i<n;++i) {
        Ainv(i,i)=0.0;
        for (std::size_t j=i+1;j<n;++j) { Complex v=0.5*(Ainv(i,j)-Ainv(j,i)); Ainv(i,j)=v; Ainv(j,i)=-v; }
    }
    orb.at(std::size_t(p))=newp; orb.at(std::size_t(q))=newq;
    return ratio;
}

LogPhase update_log_state(LogPhase state, Complex ratio) {
    const double ar=std::abs(ratio);
    if (!(ar>0.0) || !std::isfinite(ar)) return {};
    state.logabs += std::log(ar); state.phase *= ratio/ar;
    const double ap=std::abs(state.phase); if (ap>0.0) state.phase/=ap;
    return state;
}

Complex log_derivative_dF(const CMatrix& Ainv, const std::vector<int>& orb, const CMatrix& dF) {
    Complex z=0.0; const std::size_t n=orb.size();
    for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) z += Ainv(j,i)*dF(std::size_t(orb[i]),std::size_t(orb[j]));
    return 0.5*z;
}
}
