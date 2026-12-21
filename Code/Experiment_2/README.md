# Experiment 2 • Orthogonalization accuracy

Run from the Code directory. J selects the Muon quintic and C selects the classical cubic. Both use NorMuon for training. Table 4 uses the shared settings with seeds 1000–1004.

```bash
for method in J3 J5 J10 J20 C3 C5 C10 C20; do
    python Experiment_2/run.py "$method" --seed 1000
done
```

The matrix comparison uses the same 126 inputs for every polynomial. The following commands generate six layers at seven checkpoints from three separate J5 runs, then compare FP32 outputs with FP64 SVD. Seed 2 supplies the 42 held-out inputs in Experiment 3.

```bash
for seed in 0 1 2; do
    python Experiment_2/run.py J5 --seed "$seed"
done
python Experiment_2/matrix_accuracy.py --skip-synthetic --snapshots runs/Experiment_2/J5/s[012]/diagnostics --methods jordan cubic --steps 3 5 10 20 --timing-repeats 0 --output runs/exp2-errors
```

`matrix_errors.csv` contains the reported error summaries. `results.csv` contains the CNN validation and test results.
