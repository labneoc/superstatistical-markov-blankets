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
"""Near-exact total CMI(mu;eta|b) at finite eps (temp model, Q=0), no kNN.
Given the precision path, x ~ N(0, Sigma_W). p(x) = E_W[N(x; 0, Sigma_W)] is estimated
with an independent bank of M W-samples; CMI = E[ln p(x) + ln p(b) - ln p(mu,b) - ln p(eta,b)]
over n fresh samples. Jensen bias of the log of an MC mean is O(1/M); checked by varying M."""
import numpy as np, sys
from scipy.special import logsumexp
from sims import simulate, C_closed
def log_mix(xs,Sigs):
    # xs: (n,m) points; Sigs: (M,m,m) covariances -> log mean_W N(x;0,Sigma_W)
    P=np.linalg.inv(Sigs); ld=np.linalg.slogdet(Sigs)[1]; m=xs.shape[1]
    out=np.empty(len(xs))
    for i in range(0,len(xs),2000):
        z=xs[i:i+2000]; quad=np.einsum('ni,Mij,nj->nM',z,P,z)
        out[i:i+2000]=logsumexp(-0.5*quad-0.5*ld[None]-0.5*m*np.log(2*np.pi),axis=1)-np.log(len(Sigs))
    return out
def total_cmi(A,k,eps,n=20000,M=4000,seed=0):
    lam,V=np.linalg.eigh(A)
    _,_,Wb=simulate(A,k,eps,M,np.random.default_rng(seed),return_W=True)
    Sb=np.einsum('ia,Ma,ja->Mij',V,Wb/lam,V)
    x,_,_=simulate(A,k,eps,n,np.random.default_rng(seed+1),return_W=False)
    idx=lambda I: (x[:,I],Sb[:,I][:,:,I])
    return np.mean(log_mix(*idx([0,1,2]))+log_mix(*idx([1]))-log_mix(*idx([0,1]))-log_mix(*idx([2,1])))
if __name__=="__main__":
    A1=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]]); A2=np.array([[1.,-.3,0],[-.3,1.5,-.3],[0,-.3,1]])
    k=1.5; print(f"closed adiabatic C_nu={C_closed(2*k):.5f}")
    print("M-check at eps=0, A1:", [round(total_cmi(A1,k,0,M=M,seed=5),5) for M in (1000,4000)])
    for name,A in [('A1',A1),('A2',A2)]:
        for eps in [0.1,0.3,1,3,10,30]:
            v=[total_cmi(A,k,eps,seed=s) for s in (21,22)]
            print(f"{name} eps={eps:5}: total CMI {np.mean(v):.5f} ± {abs(v[0]-v[1])/2:.5f}",flush=True)
