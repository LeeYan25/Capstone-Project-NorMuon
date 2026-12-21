# Experiment 3 • Five-step polynomial coefficients

Run from the Code directory. The search uses the original fit data for seeds 0 and 1. `init.npz` contains 12 first-batch spectra and `empirical.npz` contains 84 spectra from seven training checkpoints. Each matrix has equal weight. The uniform case uses Gauss–Legendre quadrature on [0.001, 1].

```bash
python Experiment_3/search.py uniform
python Experiment_3/search.py init
python Experiment_3/search.py empirical
```

Each command performs 84 differential evolution trials. `polynomial.py` checks the constraints in Appendix C. The first selected entry in each `frozen-coefficients.json` is candidate A. Solver versions can change the selected coefficients.

For Table 5, first generate the seed-2 J5 snapshots described in Experiment 2, then run `python Experiment_3/evaluate.py`. The CNN comparison below is independent of those snapshots. Both use the full-precision coefficients from `results.csv`. The paired CNN runs use seeds 3000–3004.

```bash
for method in original uniform init empirical; do
    python Experiment_3/run.py "$method" --seed 3000
done
```

Append `-tuned` to `original`, `init` or `empirical` for the separate tuning comparison.
