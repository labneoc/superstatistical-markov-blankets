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
"""(d) Path-conditional leak for k <= 1, where the linear law of theorem 3(b) does not apply
(figure 3a squares, table S3); (e) which precision variable, if any, restores the blanket
at finite timescale separation."""
import numpy as np
from sims import simulate, cmi_knn, gauss_cmi_given_W
from small_eps_theory import slope
A1=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]]); A2=np.array([[1.,-.3,0],[-.3,1.5,-.3],[0,-.3,1]])
print("(d) Heavy regime k<=1 (E[1/beta] infinite): scaling of path-conditional leak with eps, A1")
for k in (0.75,1.0,1.5):
    v=[]
    for eps in (0.01,0.03,0.1,0.3):
        _,_,W=simulate(A1,k,eps,40000,np.random.default_rng(5+int(eps*1000)),return_W=True); v.append(gauss_cmi_given_W(A1,W))
    v=np.array(v); e=np.array([0.01,0.03,0.1,0.3])
    expo=np.polyfit(np.log(e),np.log(v),1)[0]
    print(f"   k={k}: cpath={np.round(v,5)}  log-log slope={expo:.2f}" + (f"  (theory slope 1, coef {slope(A1,k)[0]:.4f})" if k>1 else "  (theory: E[1/beta]=inf, linear law not valid)"))
print("\n(e) Which precision proxy restores the blanket at finite eps? (temp model, k=1.5)")
for name,A in [('A1',A1),('A2',A2)]:
    lam,_=np.linalg.eigh(A)
    for eps in (0.3,1.0):
        x,b,W=simulate(A,1.5,eps,40000,np.random.default_rng(77),return_W=True)
        Wbar=np.exp(np.mean(np.log(W),1))
        print(f"   {name} eps={eps}: |b {cmi_knn(x[:,0],x[:,2],x[:,1]):.4f}  |b,beta_t {cmi_knn(x[:,0],x[:,2],np.column_stack([x[:,1],b])):.4f}"
              f"  |b,filtered Wbar {cmi_knn(x[:,0],x[:,2],np.column_stack([x[:,1],Wbar])):.4f}  exact |b,path {gauss_cmi_given_W(A,W):.4f}")
