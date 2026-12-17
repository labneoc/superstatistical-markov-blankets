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
"""Proposition 1 and the q-logarithmic objectives (ESM section S5). Scalar observer: o = s + xi, xi ~ Student-t(nu=2k, scale 1/sqrt(Pi)), prior s ~ N(m, 1/Pis).
Compare fixed points of: Shannon -ln p(o,s); joint q-log -ln_q p(o,s); additive split -ln_q p(o|s) - ln_q p(s)."""
import numpy as np
from scipy import stats, optimize
k=1.5; nu=2*k; q=1+2/(nu+1); Pi=1.0; m=0.0; Pis=1.0
lik=lambda o,s: stats.t(df=nu,loc=s,scale=1/np.sqrt(Pi)).pdf(o)
pri=lambda s: stats.norm(m,1/np.sqrt(Pis)).pdf(s)
lnq=lambda z:(z**(1-q)-1)/(1-q)
objs={'Shannon  ':lambda s,o:-np.log(lik(o,s)*pri(s)),
      'joint ln_q':lambda s,o:-lnq(lik(o,s)*pri(s)),
      'split ln_q':lambda s,o:-lnq(lik(o,s))-lnq(pri(s))}
print(f"k={k}, nu={nu}, q={q:.4f}.  Posterior mode s* for increasing observation o (prior at 0):")
print("   o    "+"  ".join(objs))
for o in [0.5,1,2,3,5,8,15]:
    row=[optimize.minimize_scalar(lambda s:f(s,o),bounds=(-1,o+1),method='bounded').x for f in objs.values()]
    print(f"{o:5}  "+"  ".join(f"{v:9.4f}" for v in row))
# gradient identity: d(-ln_q p)/ds = p^(1-q) * d(-ln p)/ds
o,s,h=3.0,0.7,1e-6
P=lambda s:lik(o,s)*pri(s)
gq=(-lnq(P(s+h))+lnq(P(s-h)))/(2*h); gs=(-np.log(P(s+h))+np.log(P(s-h)))/(2*h)
print(f"\ngradient identity check: d(-ln_q p) = {gq:.6e},  p^(1-q) d(-ln p) = {P(s)**(1-q)*gs:.6e}")
