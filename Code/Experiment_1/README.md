# Experiment 1 • Convolution layout and optimizer comparisons

Run from the Code directory. Each command below runs one seed.

| Report | Conditions for `run.py` | Seeds |
| --- | --- | --- |
| Table 1 and FP32 controls | `conv-2d-bf16`, `conv-4d-bf16`, `conv-2d-fp32`, `conv-4d-fp32` | 2000–2004 |
| Table 2 | `adamw`, `muon`, `normuon` | 1000–1004 |
| Table 3 and Figure 4 | `none`, `post`, `pre`, `front` | 1000–1004 |

```bash
python Experiment_1/run.py conv-4d-bf16
python Experiment_1/run.py normuon
python Experiment_1/run.py post
python analysis.py spectra --snapshots runs/Experiment_1/post/s1000/diagnostics --output runs/post-spectra
```

`comparison.py` runs the original four-dimensional update or the flattened filter-wise update. Table 1 uses BF16 orthogonalization. Table 2 uses FP32. The placement runs disable Nesterov and share a learning rate of 0.01, auxiliary multiplier 1, zero decay and RMS 0.2. Their paired differences and filter-energy CV are in `diagnostics.json`. The separately tuned placement rows in `results.csv` are additional comparisons. `learning_curves.csv` contains the data for Figure 3.

The optional grid below writes the 54 settings per baseline, including the one extension used in the report. The `run`, `refine` and `select` subcommands execute plans, recheck the top three and select on validation accuracy.

```bash
python Experiment_1/sweep.py make --experiment 1 --stage search --variants adamw muon normuon --diagnostics none --output runs/grid.jsonl --runs-root runs/grid
```
