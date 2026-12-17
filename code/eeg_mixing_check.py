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
"""Does the universal excess survive linear mixing (volume conduction) and sensor noise?
Sources: d=6 densely coupled states with shared Gamma(k) precision (adiabatic) -> multivariate t.
Channels: y = M x (+ independent Gaussian sensor noise). Statistic: excess = CMI - Gaussian CMI (from covariance).
Exact-density MC for the noiseless case; kNN for the noisy case."""
import numpy as np
from scipy import stats
from sims import C_closed, cmi_knn, h
rng=np.random.default_rng(20261216)
k=1.5; nu=2*k; d=6
L=rng.normal(size=(d,d))*0.4; A=L@L.T+np.eye(d)*1.5      # dense source precision
S=np.linalg.inv(A)
M=rng.normal(size=(5,d))                                 # 5 'channels', full mixing
def sample(n,snr=None):
    b=rng.gamma(k,1/k,n); x=rng.multivariate_normal(np.zeros(d),S,n)/np.sqrt(b)[:,None]; y=x@M.T
    if snr is not None:
        y=y+rng.normal(size=y.shape)*np.sqrt(np.var(y,0)/snr)
    return y
def gauss_cmi(C,i,j,c):
    sub=lambda I: np.linalg.slogdet(C[np.ix_(I,I)])[1]
    return 0.5*(sub([i]+c)+sub([j]+c)-sub(c)-sub([i,j]+c))
def gauss_mi(C,i,j): return gauss_cmi(C,i,j,[])
excess_mi=h(1,nu)+h(1,nu)-h(2,nu)          # pairwise: MI_t - MI_gauss
excess_cmi=C_closed(nu)                     # triplet, scalar blocks
print(f"k={k}: predicted universal excess  MI {excess_mi:.4f}   CMI {excess_cmi:.4f}  nats")
# exact-density check, no noise
SY=M@S@M.T; n=300000; y=sample(n)
tl=lambda Z,C: stats.multivariate_t(loc=np.zeros(C.shape[0]),shape=C,df=nu).logpdf(Z)
I=np.ix_
mi_exact=np.mean(tl(y[:,[0,1]],SY[I([0,1],[0,1])])-tl(y[:,[0]],SY[I([0],[0])])-tl(y[:,[1]],SY[I([1],[1])]))
cmi_exact=np.mean(tl(y[:,[0,1,2]],SY[I([0,1,2],[0,1,2])])+tl(y[:,[2]],SY[I([2],[2])])-tl(y[:,[0,2]],SY[I([0,2],[0,2])])-tl(y[:,[1,2]],SY[I([1,2],[1,2])]))
print(f"no sensor noise, exact density: MI excess {mi_exact-gauss_mi(SY,0,1):.4f}   CMI excess {cmi_exact-gauss_cmi(SY,0,1,[2]):.4f}"
      f"   (Gaussian parts: MI {gauss_mi(SY,0,1):.3f}, CMI {gauss_cmi(SY,0,1,[2]):.3f})")
# kNN with sensor noise
for snr in (None,10,3,1):
    v=[]
    for s in range(3):
        y=sample(40000,snr); C=np.cov(y.T)
        v.append(cmi_knn(y[:,0],y[:,1],y[:,2])-gauss_cmi(C,0,1,[2]))
    print(f"kNN, SNR={snr}: CMI excess {np.mean(v):.4f} ± {np.std(v):.4f}")
