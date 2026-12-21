"""Run one report condition, keeping each condition and seed in its own directory."""
import argparse
import json
from pathlib import Path


def launch(script, cases, seed, *, seed_by_prefix=None):
    experiment = Path(script).resolve().parent.name
    parser = argparse.ArgumentParser(description=f"{experiment} training conditions")
    parser.add_argument("case", choices=cases)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, help="Stop early for a smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and exit")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = next((value for prefix, value in (seed_by_prefix or {}).items()
                          if args.case.startswith(prefix)), seed)
    out = args.output or Path("runs") / experiment / args.case / f"s{args.seed}"
    config = dict(cases[args.case], seed=args.seed, device=args.device, output=str(out),
                  max_steps=args.max_steps)
    if args.cache:
        config["cache"] = str(args.cache)
    if args.case == "axis-none" and args.seed == 5000:
        config["save_history"] = True
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    import train
    cfg = train.Config(**config).resolved()
    if not (Path(cfg.cache) / "split.pt").exists():
        parser.error("Prepare CIFAR-10 first with python data.py --root PATH")
    if args.case.startswith("conv-"):
        from Experiment_1.comparison import run_comparison
        run_comparison(cfg)
    else:
        train.run(cfg)
