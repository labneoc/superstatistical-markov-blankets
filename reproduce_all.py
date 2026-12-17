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
"""Regenerate every stored result and every figure of the paper.

    python reproduce_all.py           # everything (about 40 min on one core)
    python reproduce_all.py --quick   # skip the two long jobs (scan and exact bank), ~4 min

Outputs go to results/ and figures/. Seeds are fixed inside each script, so the
numbers should match the stored files up to floating-point differences between
platforms and library versions.
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE, RES = os.path.join(ROOT, "code"), os.path.join(ROOT, "results")
quick = "--quick" in sys.argv
# UTF-8 everywhere, so that outputs containing "±" are written and read the same way on
# Windows (whose default code page is not UTF-8) as on Linux and macOS.
env = dict(os.environ, PYTHONPATH=CODE + os.pathsep + os.environ.get("PYTHONPATH", ""),
           PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

# (script, arguments, file that receives stdout or None, long job?)
JOBS = [
    ("symbolic_checks.py", [], "symbolic_checks.txt", False),
    ("run_validate.py", [], "validate.txt", False),
    ("run_scan.py", ["temp"], None, True),            # writes scan_temp.jsonl
    ("run_scan.py", ["other"], None, True),           # writes scan_other.jsonl
    ("small_eps_theory.py", [], "small_eps_slopes.txt", False),
    ("make_scan_table.py", [], "scan_table.txt", False),
    ("exact_bank_cmi.py", [], "exact_bank.txt", True),
    ("extra_tests.py", [], "extra_tests.txt", False),
    ("regime_and_proxy.py", [], "regime_and_proxy.txt", False),
    ("projection_check.py", [], "projection_check.txt", False),
    ("observer_qlog_check.py", [], "observer_qlog_check.txt", False),
    ("eeg_mixing_check.py", [], "eeg_mixing_check.txt", False),
    ("blanket_CMI_check.py", [], "blanket_CMI_check.txt", False),
    ("wedemann_plastino_stationary_check.py", [], "wedemann_plastino_check.txt", False),
]

for script, args, out, long_job in JOBS:
    if quick and long_job:
        print(f"skip  {script} {' '.join(args)} (long job; stored output kept)")
        continue
    t = time.time()
    print(f"run   {script} {' '.join(args)}", flush=True)
    with open(os.path.join(RES, out), "w", encoding="utf-8") if out else open(os.devnull, "w") as fh:
        subprocess.run([sys.executable, os.path.join(CODE, script), *args],
                       cwd=RES, env=env, stdout=fh, check=True)
    print(f"      done in {time.time() - t:.0f} s")

print("run   figures/make_figures.py")
subprocess.run([sys.executable, os.path.join(ROOT, "figures", "make_figures.py")], cwd=ROOT, env=env, check=True)
print("All outputs regenerated.")
