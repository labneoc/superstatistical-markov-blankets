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
"""Slope of the linear small-epsilon law, equation (8) of the paper (theorem 3(b)),
for scalar blocks: CMI_path ~ lambda_min S eps / ((k-1) A_mumu A_etaeta)."""
import numpy as np
def slope(A,k):
    lam,V=np.linalg.eigh(A); c=V[0,:]*V[2,:]
    S=np.sum(np.outer(lam*c,lam*c)/np.add.outer(lam,lam))
    return lam.min()*S/((k-1)*A[0,0]*A[2,2]), S
if __name__=='__main__':
  A1=np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]]); A2=np.array([[1.,-.3,0],[-.3,1.5,-.3],[0,-.3,1]])
  for n,A in [('A1',A1),('A2',A2)]:
      for k in (1.5,3.0):
          s,S=slope(A,k); print(f"{n} k={k}: S={S:.5f}  predicted CMI_path ~ {s:.5f} * eps")
