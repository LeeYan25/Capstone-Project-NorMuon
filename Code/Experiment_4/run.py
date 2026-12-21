"""Report section 6. Residual CNN layer choice and Airbench normalization axis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import launch

cases = {}
for method in ("jordan", "svd"):
    for mode in ("neither", "tall", "wide", "both"):
        cases[f"{method}-{mode}"] = dict(model="shape", variant="normuon", method=method,
                                         row_mode=mode, lr=.06, aux_lr=.03, weight_decay=.1)
for axis in ("none", "row", "column"):
    cases[f"axis-{axis}"] = dict(model="airbench", variant="normuon", method="jordan",
                                 scale_mode="rms", row_mode="neither" if axis == "none" else "wide",
                                 normalization_axis="column" if axis == "column" else "row",
                                 lr=.03, weight_decay=.1)

if __name__ == "__main__":
    launch(__file__, cases, 1000, seed_by_prefix={"axis-": 5000})
