"""Evaluate the four saved polynomials on the same seed-2 J5 inputs (Table 5)."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Experiment_2.matrix_accuracy import snapshot_inputs
from Experiment_3.run import cases
from optim import polar, svd_polar
from tables_io import save_tables


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", default="runs/Experiment_2/J5/s2/diagnostics")
    parser.add_argument("--output", default="runs/Experiment_3/holdout")
    args = parser.parse_args()
    rows = []
    for info, z in snapshot_inputs(args.snapshots):
        target = svd_polar(z.double())
        for name in ("original", "uniform", "init", "empirical"):
            o = polar(z.float(), method="custom", steps=5, coefficients=cases[name]["coefficients"])
            error = o.double() - target
            rows.append(dict(method=name, step=info["step"], layer=info["layer"],
                             E2=float(torch.linalg.matrix_norm(error, ord=2)),
                             EF=float(error.norm() / target.norm())))
    for name in ("original", "uniform", "init", "empirical"):
        group = [r for r in rows if r["method"] == name]
        print(name, len(group), "matrices", {k: sum(r[k] for r in group)/len(group)
                                            for k in ("E2", "EF")})
    save_tables(args.output, rows)


if __name__ == "__main__":
    main()
