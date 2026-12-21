# Experiment 4 • Matrix shape and normalization axis

Run from the Code directory. The residual CNN uses seeds 1000–1004, batches of 512 and 30 epochs. Select the polar map and the layers to normalize. The `spectra` command records Appendix D's relative direction change in `direction_change` for the D rows.

```bash
for method in jordan svd; do
    for mode in neither tall wide both; do
        python Experiment_4/run.py "$method-$mode" --seed 1000
    done
done
python analysis.py shape --runs runs/Experiment_4 --output runs/shape-summary
python analysis.py spectra --snapshots runs/Experiment_4/svd-both/s1000/diagnostics --output runs/svd-spectra
```

The Airbench comparison uses seeds 5000–5004 and the same learning rate of 0.03 for all three conditions. `axis-none` at seed 5000 also saves every input matrix for the offline replay. Allow about 1.4 GiB of additional disk space for that history.

```bash
for axis in none row column; do
    python Experiment_4/run.py "axis-$axis" --seed 5000
done
python Experiment_4/geometry.py --history runs/Experiment_4/axis-none/s5000/history --stride 30 --output runs/axis-replay
```

`diagnostics.json` contains the reported geometric measurements. `check_normalization_axis.py` checks the normalization formulas on small CPU matrices.
