# MATH 4995 • Muon and NorMuon for CNNs

The four folders follow the final presentation. The convolution layout comparison is included in Experiment 1.

| Folder | Final report | What to inspect |
| --- | --- | --- |
| [Experiment 1](Experiment_1/README.md) | §§2–3 | Convolution layout, AdamW / Muon / NorMuon and normalization order |
| [Experiment 2](Experiment_2/README.md) | §4 | Newton–Schulz approximation error and CNN accuracy |
| [Experiment 3](Experiment_3/README.md) | §5, Appendix C | Five-step polynomial search and evaluation |
| [Experiment 4](Experiment_4/README.md) | §6, Appendix D | Tall and wide layers, row and column normalization |

Each folder contains a `run.py` entry point and a `results.csv` extract from the original experiments. Percentages are means over the indicated seeds. Blank test fields mean no test result was included. `shared` and `tuned` identify common and separately selected settings. New runs write to `runs/` and leave these extracts untouched.

## Quick checks

Run commands from the directory containing this README. Use Python 3.10 or 3.11 and a compatible PyTorch build. The original GPU experiments used PyTorch 2.3.0 with CUDA 12.1. Use the pinned NumPy and SciPy versions to reproduce the coefficient search.

```bash
python -m pip install -r requirements.txt
python Experiment_1/run.py normuon --dry-run
python Experiment_2/matrix_accuracy.py --shapes 8x12 --seeds 0 --methods jordan cubic --steps 3 5 10 20 --timing-repeats 0
python Experiment_4/check_normalization_axis.py
```

These checks and the three coefficient searches run without CIFAR-10. The training scripts use CUDA by default. For a CPU run pass `--device cpu`.

## Training

Extract the [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) so that `data/cifar-10-batches-py/data_batch_1` exists. Run the preparation step once. It fixes a stratified 45,000 / 5,000 split with seed 0 and keeps the 10,000 test images separate.

```bash
python data.py --root data
python Experiment_1/run.py normuon --seed 1000
python train.py --evaluate-checkpoint runs/Experiment_1/normuon/s1000/final.pt --test
```

Each command trains one condition on one seed. Use `--help` for the choices. Use a new `--output` path when repeating a run. To check the pipeline, append `--max-steps 2 --output runs/smoke`. Evaluate final models on the test set only after selecting settings on validation data.

## Shared code and sources

- `data.py` and `models.py` implement the data pipeline and the two CNNs. The Airbench model and augmentation code were adapted from [airbench94_muon.py](https://github.com/KellerJordan/cifar10-airbench/blob/master/airbench94_muon.py).
- `train.py` contains the training loop, auxiliary optimizers and evaluation. `launch.py` selects the report settings. Airbench runs use eight epochs, batches of 2,000, FP32 and no test-time augmentation. The six hidden convolution weights use the optimizer under study.
- `optim/optimizers.py` implements the CNN adaptations. `optim/polar.py` implements the polynomial and SVD operations. The reference sources are [muon.py](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py) and [normuon.py](https://github.com/zichongli5/NorMuon/blob/c6989a8354730695d9f5a9faa6c55eeb24865209/normuon.py).
- `analysis.py` summarizes runs and reads saved diagnostics. `tables_io.py` writes results. The original cluster scheduling scripts, raw data and model checkpoints are omitted.
