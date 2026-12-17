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
"""First check of the closed-form blanket leak (theorem 2): table of CMI against k,
and an exact-density Monte Carlo estimate at k = 1.5 for the strongly coupled matrix A1."""
import numpy as np
from scipy.special import gammaln, digamma
from scipy import stats
# Entropy (nats) of d-dim multivariate Student-t, nu dof, unit-determinant scale
def h(d,nu):
    return (gammaln(nu/2)+0.5*d*np.log(nu*np.pi)-gammaln((nu+d)/2)
            +0.5*(nu+d)*(digamma((nu+d)/2)-digamma(nu/2)))
# CMI(mu;eta|b), scalar blocks, zero partial correlation (sparse coupling):
# Gaussian log|Sigma| terms cancel exactly, leaving a function of nu only
def cmi(nu,dm=1,de=1,db=1):
    return h(dm+db,nu)+h(de+db,nu)-h(db,nu)-h(dm+de+db,nu)
print(" k    nu    q(1D marg)   CMI nats")
for k in [0.5,1,2,3,5,10,50,1e3]:
    nu=2*k; print(f"{k:5g} {nu:6g}  {1+2/(nu+1):8.4f}   {cmi(nu):.5f}")
# Monte Carlo check: superstatistical chain mu-b-eta, Gamma(k) precision shared
rng=np.random.default_rng(20261216)
k=1.5; nu=2*k; n=400000
A=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]])   # V=1/2[(mu-b)^2+(eta-b)^2+b^2]; precision A (order mu,b,eta)
S=np.linalg.inv(A)
beta=rng.gamma(k,1/k,n)                        # mean precision 1
z=rng.multivariate_normal(np.zeros(3),S,n)/np.sqrt(beta)[:,None]
def logt(x,Sig):
    return stats.multivariate_t(loc=np.zeros(Sig.shape[0]),shape=Sig,df=nu).logpdf(x)
mu,b,eta=z[:,0],z[:,1],z[:,2]
I=np.ix_
est=np.mean(logt(z,S)+logt(z[:,[1]],S[I([1],[1])])
            -logt(z[:,[0,1]],S[I([0,1],[0,1])])-logt(z[:,[2,1]],S[I([2,1],[2,1])]))
print(f"\nMC (n={n}, k={k}): CMI = {est:.5f}  (closed form {cmi(nu):.5f}); partial corr(mu,eta|b) =",
      round(-np.linalg.inv(np.cov(z.T))[0,2]/np.sqrt(np.linalg.inv(np.cov(z.T))[0,0]*np.linalg.inv(np.cov(z.T))[2,2]),4))
# conditional on beta: Gaussian with zero partial corr -> CMI exactly 0
