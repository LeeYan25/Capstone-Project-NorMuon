"""Report section 5. Use the recorded coefficients at full precision."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import launch

cases = {}
with Path(__file__).with_name("results.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        name = row["method"].lower().removesuffix("-a")
        if row["protocol"] == "tuned":
            name += "-tuned"
        cases[name] = dict(variant="normuon", method="custom", steps=5,
                           coefficients=[float(row[k]) for k in ("a", "b", "c")],
                           lr=float(row["main_lr"]), aux_scale=float(row["aux_sgd_multiplier"]),
                           weight_decay=float(row["main_weight_decay"]))

if __name__ == "__main__":
    launch(__file__, cases, 3000)
