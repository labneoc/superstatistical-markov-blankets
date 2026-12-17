# -----------------------------------------------------------------------------
# Shared precision fluctuations break Markov blankets: superstatistics links
# nonadditive entropy to the free energy principle -- code accompanying the paper.
#
# Author:      Bruno Duarte Gomes <brunodgomes@ufpa.br>
# Affiliation: Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de
#              Ciências Biológicas, and Laboratório de Simulação e Biologia
#              Computacional, Centro de Computação de Alto Desempenho e
#              Inteligência Artificial, Universidade Federal do Pará (UFPA),
#              Belém, PA, Brazil
# Repository:  https://github.com/labneoc/superstatistical-markov-blankets
# Licence:     MIT (see LICENSE). Copyright (c) 2026 Bruno Duarte Gomes
# -----------------------------------------------------------------------------
"""Additional tests reported in the paper: (a) closed form vs exact-density Monte Carlo
for several block dimensions (table S2, top); (b) Gamma vs log-normal shared precision at
matched kurtosis (figure 4a); (c) independent precision on each state (figure 4a)."""
import numpy as np
from scipy import stats
from scipy.special import logsumexp
from sims import C_closed, cmi_knn
rng=np.random.default_rng(20261216)

def sparse_A(dm,db,de,rng):
    """SPD precision with zero mu-eta block (sparse coupling through b)."""
    n=dm+db+de
    while True:
        L=rng.normal(size=(n,n))*0.5; A=L@L.T+n*np.eye(n)*0.5
        A[:dm,dm+db:]=0; A[dm+db:,:dm]=0
        if np.all(np.linalg.eigvalsh(A)>0.1): return A

def mc_cmi_mixture(A,dm,db,de,logpdf_fn,sampler,n=200000):
    """Exact-density Monte Carlo CMI for a Gaussian scale mixture with precision beta*A."""
    S=np.linalg.inv(A); x=sampler(S,n)
    im=list(range(dm)); ib=list(range(dm,dm+db)); ie=list(range(dm+db,dm+db+de))
    sub=lambda idx: (x[:,idx],S[np.ix_(idx,idx)])
    return np.mean(logpdf_fn(*sub(im+ib+ie))+logpdf_fn(*sub(ib))-logpdf_fn(*sub(im+ib))-logpdf_fn(*sub(ie+ib)))

# ---- (a) block dimensions, Gamma mixing (multivariate t) ----
print("(a) Block dimensions, closed form vs exact-density MC (k=1.5, nu=3)")
nu=3.0
tlog=lambda z,S: stats.multivariate_t(loc=np.zeros(S.shape[0]),shape=S,df=nu).logpdf(z)
def tsamp(S,n):
    b=rng.gamma(nu/2,2/nu,n); return rng.multivariate_normal(np.zeros(S.shape[0]),S,n)/np.sqrt(b)[:,None]
for dm,db,de in [(1,1,1),(2,1,2),(1,2,1),(2,2,1),(3,1,1)]:
    A=sparse_A(dm,db,de,rng)
    print(f"   dims (mu,b,eta)=({dm},{db},{de}): closed {C_closed(nu,dm,de,db):.5f}  MC {mc_cmi_mixture(A,dm,db,de,tlog,tsamp):.5f}"
          f"   asymptotic dm*de/(2nu^2) = {dm*de/(2*nu**2):.5f}")

# ---- (b) non-Gamma mixing at matched excess kurtosis ----
print("\n(b) Shared precision: Gamma(k=4) vs log-normal with the same marginal excess kurtosis (=1.5)")
gh_x,gh_w=np.polynomial.hermite_e.hermegauss(80); gh_lw=np.log(gh_w/np.sqrt(2*np.pi))
s2=np.log(1.5); s=np.sqrt(s2)
def ln_logpdf(z,S):
    n=S.shape[0]; P=np.linalg.inv(S); quad=np.einsum('ni,ij,nj->n',z,P,z)
    lb=s*gh_x-s2/2                                        # log beta, mean beta = 1
    lp=0.5*n*lb[None,:]-0.5*np.exp(lb)[None,:]*quad[:,None]
    return logsumexp(lp+gh_lw[None,:],axis=1)-0.5*np.linalg.slogdet(S)[1]-0.5*n*np.log(2*np.pi)
def ln_samp(S,n):
    b=np.exp(rng.normal(-s2/2,s,n)); return rng.multivariate_normal(np.zeros(S.shape[0]),S,n)/np.sqrt(b)[:,None]
A=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]])
nu4=8.0; tlog4=lambda z,S: stats.multivariate_t(loc=np.zeros(S.shape[0]),shape=S,df=nu4).logpdf(z)
def tsamp4(S,n):
    b=rng.gamma(nu4/2,2/nu4,n); return rng.multivariate_normal(np.zeros(S.shape[0]),S,n)/np.sqrt(b)[:,None]
x=tsamp4(np.linalg.inv(A),400000)[:,0]; print(f"   Gamma k=4: marginal excess kurtosis (sample) {stats.kurtosis(x):.2f}; CMI closed {C_closed(nu4):.5f}, MC {mc_cmi_mixture(A,1,1,1,tlog4,tsamp4):.5f}")
x=ln_samp(np.linalg.inv(A),400000)[:,0]; print(f"   log-normal : marginal excess kurtosis (sample) {stats.kurtosis(x):.2f}; CMI MC {mc_cmi_mixture(A,1,1,1,ln_logpdf,ln_samp):.5f}")

# ---- (c) local (per-node, independent) precision, adiabatic ----
print("\n(c) Independent precision per node (adiabatic), temp model: blanket given ALL betas?")
lam,V=np.linalg.eigh(A)
for k in (1.5,3.0):
    n=40000; B=rng.gamma(k,1/k,(n,3))
    Dt=np.einsum('ia,na,ja->nij',V,1/B,V)                 # V^T diag(1/beta) V  (eigenbasis)
    St=2*Dt/np.add.outer(lam,lam)[None]                   # A S + S A = 2 diag(1/beta)  (gamma=1)
    S=np.einsum('ia,nab,jb->nij',V,St,V)
    P=np.linalg.inv(S); rho=-P[:,0,2]/np.sqrt(P[:,0,0]*P[:,2,2])
    exact_given_betas=np.mean(-0.5*np.log1p(-rho**2))
    L=np.linalg.cholesky(S); x=np.einsum('nij,nj->ni',L,rng.standard_normal((n,3)))
    print(f"   k={k}: CMI(mu;eta|b) kNN {cmi_knn(x[:,0],x[:,2],x[:,1]):.4f}   exact CMI(mu;eta|b, all betas) {exact_given_betas:.4f}"
          f"   (shared-precision value C_nu {C_closed(2*k):.4f})")
