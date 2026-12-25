# Supplementary code

Reproduces every numerical result, table and figure in Section 7 of
"Decision-Support for Regime-Shift Detection in State-Dependent Stochastic Complex Systems".

Tested with Python 3.13 (Linux and Windows), NumPy 2.5, SciPy 1.18, Matplotlib 3.11 (and mpmath, used by
check_claims.py for the multiple-precision check). Random seeds are fixed in the scripts.

## Modules

| File | Content |
|---|---|
| `qdsolver.py` | Monotone finite-difference solver for the state-dependent detection problem in the coordinates (u, y) = (F(x), log-odds); policy (Howard) iteration with sparse LU; boundary extraction |
| `solve1d.py` | One-dimensional (constant-SNR) version of the same scheme |
| `exact1d.py` | Semi-analytic Shiryaev threshold and value (smooth-fit equation, adaptive quadrature) |
| `nonlinear.py` | Exponential delay penalty: solver on the state (y, r) |

## Run order

The scripts create the `results/` and `output/` folders themselves and can be started
from any working directory (they switch to their own folder first). Run everything with

```bash
python run_all.py            # runs missing steps in order; finished steps are skipped
python run_all.py --force    # recompute everything
```

or run the steps individually in this order:

```bash
python bench1d.py        # constant-SNR benchmark            -> results/bench1d.json
python run_main.py       # state-dependent study, 3 grids    -> results/main.json, main_fine.npz
python run_sens.py       # sensitivity study                  -> results/sens.json
python mc.py 0.0         # Monte Carlo, optimal rules         -> results/mc_x0.0.npz
python mc_analyze.py 0.0 #                                    -> results/mc_summary_x0.0.json
python mc2.py inc        # value of state augmentation        -> results/mc2_inc.json
python mc2.py dec        #                                    -> results/mc2_dec.json
python nonlinear.py      # exponential delay penalty          -> results/nonlinear.json
python nl_check.py       # grid / domain check                -> results/nl_check.json
python mc_nl.py          # Monte Carlo, exponential penalty   -> results/mc_nl.json
python make_figs.py      # Figures 2-5                        -> output/Fig*.pdf
python make_tables.py    # LaTeX table bodies                 -> output/tab_*.tex
python check_claims.py   # audit of all numbers in the text    -> output/claims_report.txt
```

`results_reference.zip` (separate download) contains the result files used in the
manuscript. Unzip it into `results/` to regenerate the figures and tables in seconds,
or to compare your own run against them.

Approximate run times on a two-core machine: `run_main.py` 5 min, `run_sens.py` 10 min,
each Monte Carlo script 2-15 min. The 2D solve on the finest grid (h = 0.02, about
5.5e5 unknowns) needs about 2 GB of memory.
