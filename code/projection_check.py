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
"""Theorem 4 check: the projected (Gyongy) Ito SDE dx = -g a x dt + sqrt(2 g (k+V)/(k+d/2-1)) dW, V = a x^2/2, d=1,
must have stationary Student-t, nu=2k, scale 1/sqrt(a). Euler-Maruyama with dt = 0.002, T = 40,
N = 100 000 independent replicas, fixed seed."""
import numpy as np
from scipy import stats
rng=np.random.default_rng(20261216); g=1.0; a=2.0; d=1
for k in (1.5,3.0):
    N=100000; x=rng.standard_normal(N)/np.sqrt(a); dt=2e-3; T=40.0
    for _ in range(int(T/dt)):
        V=a*x*x/2; D=g*(k+V)/(k+d/2-1)
        x=x-g*a*x*dt+np.sqrt(2*D*dt)*rng.standard_normal(N)
    qs=[0.5,0.75,0.9,0.99,0.999]
    th=stats.t(df=2*k,scale=1/np.sqrt(a)).ppf(qs)
    print(f"k={k}: quantiles sim {np.round(np.quantile(x,qs),3)}  t(nu={2*k}) {np.round(th,3)}  KS p={stats.kstest(x,stats.t(df=2*k,scale=1/np.sqrt(a)).cdf).pvalue:.3f}")
