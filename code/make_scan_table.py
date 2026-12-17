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
"""Summarise scan_temp.jsonl and scan_other.jsonl (from run_scan.py) into scan_table.txt."""
import json, numpy as np
from small_eps_theory import slope
A = {'A1': np.array([[1., -1, 0], [-1, 3, -1], [0, -1, 1]]),
     'A2': np.array([[1., -.3, 0], [-.3, 1.5, -.3], [0, -.3, 1]])}
print("Scan: 3 seeds x N=40000 each. cb=CMI(mu;eta|b) kNN; cbb=CMI(mu;eta|b,beta_t) kNN; "
      "cpath=exact CMI given the precision path (temp, Q=0)")
for f in ('scan_temp.jsonl', 'scan_other.jsonl'):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        m = lambda key: f"{np.mean(r[key]):.4f}±{np.std(r[key]):.4f}"
        if r['model'] == 'temp':
            th = slope(A[r['A']], r['k'])[0] * r['eps']
            tail = f"cpath {m('cpath')} (linear theory {th:.4f})"
        else:
            tail = "cpath       -       (linear theory   -  )"
        print(f"{r['model']:<6} {r['A']} k={r['k']} eps={r['eps']:<5} | cb {m('cb')} | cbb {m('cbb')} | {tail}")
