"""Report sections 2 and 3. Convolution layouts, baselines and normalization order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import launch


cases = {
    "adamw": dict(variant="adamw", lr=1., aux_scale=.3, weight_decay=.1),
    "muon": dict(variant="muon", lr=.6, weight_decay=.1),
    "normuon": dict(variant="normuon", lr=.6, weight_decay=.1),
}
# The placement ablation uses Post's shared setting for all four rules.
for name, variant in [("none", "muon_rms"), ("post", "post"), ("pre", "pre_momentum"),
                      ("front", "front_gradient")]:
    cases[name] = dict(variant=variant, lr=.01, aux_scale=1., weight_decay=0., scale_mode="rms")

for name, variant in [("2d-fp32", "normuon"), ("2d-bf16", "normuon_2d_bf16"),
                      ("4d-fp32", "normuon_official4d_fp32"), ("4d-bf16", "normuon_official4d_bf16")]:
    cases["conv-" + name] = dict(variant=variant, lr=.6, weight_decay=.1,
                                 aux_scale=.3 if name == "4d-bf16" else 1.)

if __name__ == "__main__":
    launch(__file__, cases, 1000, seed_by_prefix={"conv-": 2000})
