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
"""Validation of the simulator (table S1): k-NN estimator against the closed form,
direct SDE against the representation of theorem 1, and the stationary law of beta."""
import numpy as np, time
from sims import *
A1=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]]); k=1.5; N=40000
print("VALIDATION A: estimator bias at eps=0 (closed form known)")
for kk_ in [1.0,1.5,3.0,6.0]:
    v=[cmi_knn(*(lambda x:(x[:,0],x[:,2],x[:,1]))(simulate(A1,kk_,0,N,np.random.default_rng(s))[0])) for s in (1,2,3)]
    print(f"  k={kk_}: closed {C_closed(2*kk_):.4f}  kNN {np.mean(v):.4f} ± {np.std(v):.4f}")
print("VALIDATION B: direct SDE marginal vs W-representation (temp model, Q=0)")
for eps in [0.1,1.0,10.0]:
    t=time.time()
    x,b,W=simulate(A1,k,eps,N,np.random.default_rng(7),return_W=True)
    lam,V=np.linalg.eigh(A1)
    xr=(np.random.default_rng(8).standard_normal(x.shape)*np.sqrt(W/lam))@V.T
    q=[0.5,0.9,0.99]
    print(f"  eps={eps}: var direct {np.round(x.var(0),3)} rep {np.round(xr.var(0),3)} | |x0| quantiles direct {np.round(np.quantile(abs(x[:,0]),q),3)} rep {np.round(np.quantile(abs(xr[:,0]),q),3)}  ({time.time()-t:.0f}s)")
print("VALIDATION C: beta stationary under exact CIR (eps=1, k=1.5): mean, var, expected 1, 1/k")
x,b,_=simulate(A1,k,1.0,N,np.random.default_rng(9)); print("  ",round(b.mean(),4),round(b.var(),4),round(1/k,4))
