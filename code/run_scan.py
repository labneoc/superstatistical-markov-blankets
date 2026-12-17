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
"""Parameter scan behind figure 3a and table S3.

    python run_scan.py temp    # temperature model, A1 and A2, k = 1.5 and 3
    python run_scan.py other   # solenoidal flow (Q != 0) and stiffness model, k = 1.5

Writes scan_<job>.jsonl in the working directory: for each configuration and three seeds,
the k-NN leak given b (cb), the k-NN leak given b and beta_t (cbb) and, for the
temperature model with Q = 0, the exact leak given the precision path (cpath)."""
import numpy as np, json, sys, time
from sims import *
A={'A1':np.array([[1.,-1,0],[-1,3,-1],[0,-1,1]]),'A2':np.array([[1.,-.3,0],[-.3,1.5,-.3],[0,-.3,1]])}
Qm=np.array([[0,1.,0],[-1,0,1.],[0,-1.,0]])       # antisymmetric, couples mu-b and b-eta only
EPS=[0,0.03,0.1,0.3,1,3,10,30]; N=40000; SEEDS=(11,12,13)
jobs={'temp':[('temp',a,k,None) for a in ('A1','A2') for k in (1.5,3.0)],
      'other':[('temp_Q',a,1.5,Qm) for a in ('A1','A2')]+[('stiff',a,1.5,None) for a in ('A1','A2')]}[sys.argv[1]]
out=open(f'scan_{sys.argv[1]}.jsonl','w',encoding='utf-8')
for model,an,k,Q in jobs:
    for eps in EPS:
        t=time.time(); r={'model':model,'A':an,'k':k,'eps':eps,'cb':[],'cbb':[],'cpath':[]}
        for s in SEEDS:
            x,b,W=simulate(A[an],k,eps,N,np.random.default_rng(1000*s+int(eps*100)),
                           model=('stiff' if model=='stiff' else 'temp'),Q=Q,return_W=(model=='temp'))
            r['cb'].append(cmi_knn(x[:,0],x[:,2],x[:,1]))
            r['cbb'].append(cmi_knn(x[:,0],x[:,2],np.column_stack([x[:,1],b])))
            if model=='temp': r['cpath'].append(gauss_cmi_given_W(A[an],W))
        r['sec']=round(time.time()-t); out.write(json.dumps(r)+'\n'); out.flush()
