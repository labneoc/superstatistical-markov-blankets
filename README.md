# Shared precision fluctuations break Markov blankets

Code, stored results and paper source for

> Gomes BD. *Shared precision fluctuations break Markov blankets: superstatistics links nonadditive entropy to the free energy principle.* Submitted to *Journal of the Royal Society Interface* (2026).

Every number in the paper is printed by a script in this repository into a stored file, and one command rebuilds all of them, plus the four figures, on an ordinary laptop.

Repository: <https://github.com/labneoc/superstatistical-markov-blankets>

---

## The result in one paragraph

Take the linear diffusion that the free energy principle (FEP) uses to define a Markov blanket. Internal states μ and external states η couple only through blanket states *b*, so μ and η are conditionally independent given *b*. Now let one thing fluctuate: a **precision** (inverse temperature) β that is **shared by all states** and drifts slowly with a Gamma(*k*, *k*) law. Three things happen:

1. **The stationary density becomes a q-Gaussian** (a multivariate Student-*t*, ν = 2*k*), with Tsallis index *q*ₙ = 1 + 2/(2*k* + *n*) for an *n*-dimensional marginal. The index is fixed by a measurable quantity, the relative variance of the precision, 1/*k*.
2. **The blanket leaks.** In the adiabatic limit the conditional mutual information CMI(μ; η | *b*) has a closed form that does not depend on any coupling, only on *k* and the block sizes: 0.0256 nats at *k* = 1.5 for scalar blocks, decaying as 1/(8*k*²).
3. **No precision variable fixes it at finite timescale separation.** Adding β to the blanket closes the leak only if β is infinitely slow. For any finite ratio ε of state to precision timescales, conditioning on the whole precision history leaves a leak that grows linearly in ε, with a slope set by the couplings and by the roughness of the precision dynamics.

On the way, the nonlinear Fokker–Planck equation of nonextensive statistics appears as the mean-field closure of the Markov projection of these dynamics, and an observer inferring causes under the same model gets the robust Student-*t* gain, peaking at |ε| = √(2*k*) σ, with the **same *k***. Everything reduces to the Gaussian FEP as *k* → ∞ (*q* → 1).

| Quantity | Gaussian FEP | Rényi FEP | This model |
|---|---|---|---|
| Stationary density | Gaussian | Gaussian | q-Gaussian, *q*ₙ = 1 + 2/(2*k*+*n*) |
| Blanket under sparse coupling | exact | exact | leaks, universal *C*ν (adiabatic) |
| Blanket after conditioning on precision | n/a | n/a | exact only at ε = 0 |
| Observer gain on large errors | linear | linear (Gaussian model) | redescending, peak at √(2*k*) σ |
| What fixes *q* | n/a | free order α | precision variance, 1/*k* |

---

## Repository layout

```
code/        simulators, estimators and one script per result
results/     stored output of every script (what the paper quotes)
figures/     make_figures.py and the four figures (600 dpi PNG)
paper/       LaTeX source, PDF and Word versions of the paper and the supplement
             (build_docx.py makes the Word files from the LaTeX source)
reproduce_all.py
```

| Script (`code/`) | What it does | Output (`results/`) |
|---|---|---|
| `sims.py` | exact-step simulators (noncentral-χ² CIR, exact Ornstein–Uhlenbeck blocks), closed-form leak, kNN CMI estimator, exact path-conditional CMI | (library) |
| `symbolic_checks.py` | SymPy: large-ν expansion of the leak, zero flux of the projected diffusion, both Helmholtz forms, affine *q*-surprisal, observer gains | `symbolic_checks.txt` |
| `run_validate.py` | estimator bias, direct SDE vs exact representation, stationary law of β | `validate.txt` |
| `run_scan.py temp` / `other` | 64 configurations × 3 seeds: models, couplings, *k*, ε | `scan_temp.jsonl`, `scan_other.jsonl` |
| `small_eps_theory.py` | slopes of the linear small-ε law | `small_eps_slopes.txt` |
| `make_scan_table.py` | readable summary of the scan | `scan_table.txt` |
| `exact_bank_cmi.py` | total leak at finite ε without kNN (exact scale-mixture Monte Carlo) | `exact_bank.txt` |
| `extra_tests.py` | block dimensions, log-normal vs Gamma precision, local precision | `extra_tests.txt` |
| `regime_and_proxy.py` | heavy regime *k* ≤ 1, which precision proxy to condition on | `regime_and_proxy.txt` |
| `projection_check.py` | the projected (Gyöngy) diffusion has the Student-*t* steady state | `projection_check.txt` |
| `observer_qlog_check.py` | Shannon vs joint vs split *q*-log posterior modes | `observer_qlog_check.txt` |
| `eeg_mixing_check.py` | the information excess survives linear mixing (volume conduction); effect of sensor noise | `eeg_mixing_check.txt` |
| `blanket_CMI_check.py` | first check of the closed form across *k* | `blanket_CMI_check.txt` |
| `wedemann_plastino_stationary_check.py` | corrected stationary solution of the nonlinear Fokker–Planck equation in Wedemann & Plastino (ICANN 2020) | `wedemann_plastino_check.txt` |

---

## Reproduce

Requirements: Python ≥ 3.10 with NumPy, SciPy, SymPy and Matplotlib. No GPU.

```bash
git clone https://github.com/labneoc/superstatistical-markov-blankets.git
cd superstatistical-markov-blankets
python -m venv .venv
.venv\Scripts\activate          # Windows;  on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python reproduce_all.py --quick  # ~4 min: everything except the two long jobs
python reproduce_all.py          # ~40 min on one core: everything
```

All seeds are fixed. On the reference machine (Linux, Python 3.13, NumPy 2.5, SciPy 1.18) a full run reproduces every stored number exactly (verified on 16 December 2026; the scan files also record run times, which naturally differ). Other platforms and library versions can differ in the last printed digit of the Monte Carlo results. `reproduce_all.py` runs every script in UTF-8 mode, so it works unchanged on Windows; if you run a script by hand on Windows, set `PYTHONUTF8=1` first (outputs contain the character ±).

Each script can also be run on its own from `results/`, with `code/` on the Python path:

```bash
cd results
PYTHONPATH=../code python ../code/extra_tests.py > extra_tests.txt          # Linux / macOS
set "PYTHONPATH=..\code" && set "PYTHONUTF8=1" && python ..\code\extra_tests.py > extra_tests.txt   # Windows cmd
```

To use the closed form directly:

```python
import sys; sys.path.insert(0, "code")
from sims import C_closed
C_closed(nu=3.0)                    # 0.02564 nats: scalar blocks, k = 1.5
C_closed(3.0, dm=2, de=2, db=1)     # 0.07213 nats
```

---

## How the numbers were checked

* **Closed form vs exact density.** Monte Carlo over the exact Student-*t* densities, with a new random sparse coupling matrix for every point, agrees with the closed form within two standard errors for *k* from 0.75 to 8 and three block structures (`figures/fig2_mc.txt`).
* **Simulator.** The CIR precision uses the exact noncentral-χ² transition; the states use exact Ornstein–Uhlenbeck blocks. An earlier Euler step for the CIR process produced spikes in 1/β and impossible leaks; it was discarded.
* **Three estimators.** Exact-density Monte Carlo where the density is known; the exact Gaussian CMI given the precision path; and kNN (Frenzel–Pompe) only where nothing better exists, with its bias measured against the closed form.
* **Symbolic.** Every identity used in the proofs is checked in SymPy.

What did **not** survive, stated in the paper: the universal leak holds only adiabatically (ε ≲ 0.1), the scaling for *k* ≤ 1 is a conjecture, and the observer's update rule is the known Student-*t* rule. What is new is that one *k* sets the leak, the effective diffusion and the gain together.

---

## Cite

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0.

Every code file carries the author, affiliation and licence in its header.

## Contact

Bruno Duarte Gomes · Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de Ciências Biológicas, Universidade Federal do Pará, Belém, Brazil · brunodgomes@ufpa.br
