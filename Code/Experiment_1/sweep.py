"""Small JSONL experiment plans: generate, run, refine top 3, select, confirm.

Each GPU runs an independent shard. No job scheduler or distributed training.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import statistics

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, run, write_json


VARIANTS = ["adamw", "muon", "normuon", "muon_rms", "post", "pre_momentum", "front_gradient"]
IGNORED = {"output", "device", "seed", "diagnostics", "save_history", "max_steps"}
ALGORITHM = ("model", "variant", "method", "steps", "coefficients", "row_mode", "scale_mode")


def key(config, algorithm=False):
    cfg = {k: config.get(k) for k in ALGORITHM} if algorithm else {k: v for k, v in config.items() if k not in IGNORED}
    return json.dumps(cfg, sort_keys=True)


def read_plan(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save_plan(configs, path, runs_root):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for cfg in configs:
        cfg = asdict(Config(**cfg).resolved())
        identity = key(cfg) + str(cfg["seed"]) + cfg["diagnostics"] + str(cfg["save_history"])
        if identity in seen:
            continue
        seen.add(identity)
        digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
        cfg["output"] = str(Path(runs_root) / ("%s-%s-k%s-s%s-%s" %
                            (cfg["model"], cfg["variant"], cfg["steps"], cfg["seed"], digest)))
        rows.append(cfg)
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in rows))
    print("Saved %d runs to %s" % (len(rows), path))


def base_config(path):
    if path is None:
        return {}
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, list):
        if len(obj) == 1:
            obj = obj[0]
        else:
            choices = [c for c in obj if c["variant"] == "normuon" and c["method"] == "jordan" and c["steps"] == 5]
            if len(choices) != 1:
                raise ValueError("--base must identify one config (normally selected NorMuon/J5)")
            obj = choices[0]
    return {k: v for k, v in obj.items() if k not in ("output", "seed", "max_steps")}


def make_plan(args):
    base = base_config(args.base)
    if args.stage == "confirm":
        if not args.selected:
            raise ValueError("confirm requires --selected from the select command")
        configs = json.loads(Path(args.selected).read_text())
        seeds = args.seeds or list(range(1000, 1005))
        expanded = [dict(c, seed=s, diagnostics=args.diagnostics, save_history=args.save_history)
                    for c in configs for s in seeds]
        save_plan(expanded, args.output, args.runs_root)
        return
    seeds = args.seeds or ([0] if args.stage == "search" else list(range(1000, 1005)))
    variants = []
    if args.experiment == 1:
        for variant in (args.variants or VARIANTS):
            variants.append(dict(base, model="airbench", variant=variant, method="jordan",
                                 steps=3 if variant == "airbench" else 5,
                                 beta1=.6 if variant == "airbench" else .95,
                                 coefficients=None, row_mode="both", scale_mode=None))
    elif args.experiment in (2, 3):
        methods = args.methods or ["jordan", "cubic"]
        methods_and_coeffs = [(method, None) for method in methods if method != "custom"]
        for coefficients in (args.coefficients or []):
            methods_and_coeffs.append(("custom", coefficients))
        if "custom" in methods and not args.coefficients:
            raise ValueError("custom requires --coefficients A B C; it can be repeated")
        for method, coefficients in methods_and_coeffs:
            # Iteration count has no meaning for SVD: include that control once.
            for steps in ([5] if method == "svd" else args.steps):
                variants.append(dict(base, model="airbench", variant="normuon", row_mode="both",
                                     method=method, steps=steps, coefficients=coefficients))
        if args.calibration:
            calibration = json.loads(Path(args.calibration).read_text())
            steps = calibration.get("Kc", calibration.get("selected_steps"))
            if steps is None:
                raise ValueError("calibration JSON must contain Kc or selected_steps (60 when not passed)")
            variants.append(dict(base, model="airbench", variant="normuon", row_mode="both",
                                 method="cubic", steps=steps, coefficients=None))
    else:
        methods = ["jordan"] if args.stage == "search" else ["jordan", "svd"]
        modes = ["neither"] if args.stage == "search" else ["neither", "tall", "wide", "both"]
        for method, mode in itertools.product(methods, modes):
            variants.append(dict(base, model="shape", variant="normuon", method=method,
                                 steps=5, coefficients=None, row_mode=mode))
    expanded = []
    for cfg in variants:
        if args.stage == "search":
            if cfg["variant"] == "airbench":
                rates = [.24 * 10 ** (-1 + i * .2) for i in range(12)]
                decays = [0.]
            else:
                rates = [.002, .006, .02, .06] if cfg["variant"] in ("muon", "normuon") else [1e-4, 1e-3, 1e-2, .1]
                decays = [0., .01, .1]
                if args.experiment == 1:
                    # Include the one-round grid extension triggered in the report.
                    rates = ([.0002] + rates + [.6] if cfg["variant"] in ("muon", "normuon")
                             else [1e-5] + rates + [1.])
            aux_name = "aux_lr" if cfg["model"] == "shape" else "aux_scale"
            aux_values = [1e-4, .0017320508, .03] if cfg["model"] == "shape" else [.3, 1., 3.]
            settings = [dict(cfg, lr=lr, weight_decay=wd, **{aux_name: aux})
                        for lr, wd, aux in itertools.product(rates, decays, aux_values)]
        else:
            settings = [cfg]
        for setting, seed in itertools.product(settings, seeds):
            expanded.append(dict(setting, seed=seed, diagnostics=args.diagnostics, save_history=args.save_history))
    save_plan(expanded, args.output, args.runs_root)


def completed(plan):
    results = []
    for cfg in plan:
        path = Path(cfg["output"]) / "summary.json"
        if not path.exists():
            raise ValueError("Missing result: %s; finish this plan before selecting" % path)
        result = json.loads(path.read_text())
        if key(result["config"]) != key(cfg) or result["config"]["seed"] != cfg["seed"]:
            raise ValueError("Result does not match plan: %s" % path)
        if result["status"] == "completed" and not result.get("budget_complete", False):
            raise ValueError("Short smoke runs cannot enter selection: %s" % path)
        results.append((cfg, result))
    return results


def rank_configurations(results):
    grouped = defaultdict(list)
    for cfg, result in results:
        grouped[key(cfg)].append((cfg, result))
    by_algorithm = defaultdict(list)
    for runs in grouped.values():
        cfg = runs[0][0]
        if any(r["status"] != "completed" for _, r in runs):
            continue
        # Multiple seeds jointly decide; never select a checkpoint on test data.
        acc = statistics.mean(r["val_acc"] for _, r in runs)
        loss = statistics.mean(r["val_loss"] for _, r in runs)
        by_algorithm[key(cfg, algorithm=True)].append((acc, loss, cfg))
    for group in by_algorithm.values():
        group.sort(key=lambda x: (-x[0], x[1]))
    return by_algorithm


def refine(args):
    results = completed(read_plan(args.plan))
    ranked = rank_configurations(results)
    expected = {key(c, algorithm=True) for c, _ in results}
    if set(ranked) != expected:
        raise ValueError("An algorithm has no successful search trial; inspect failed summaries")
    configs = []
    for group in ranked.values():
        if len(group) < 3:
            raise ValueError("Need three successful configs per algorithm; inspect failures before refinement")
        for _, _, cfg in group[:3]:
            for seed in args.seeds:
                if seed == cfg["seed"]:
                    raise ValueError("Refinement seeds must differ from the initial search seed")
                configs.append(dict(cfg, seed=seed))
    save_plan(configs, args.output, args.runs_root)


def select(args):
    first = completed(read_plan(args.plan))
    refined = completed(read_plan(args.refined_plan))
    candidate_keys = {key(c) for c, _ in refined}
    originals = {key(c) for c, _ in first}
    if not candidate_keys <= originals:
        raise ValueError("Refined configs do not match the original search")
    rows = [(c, r) for c, r in first if key(c) in candidate_keys] + refined
    seed_sets = defaultdict(set)
    for c, _ in rows:
        seed_sets[key(c)].add(c["seed"])
    if any(len(v) != 3 for v in seed_sets.values()):
        raise ValueError("Selection requires three distinct tuning seeds per candidate")
    ranked = rank_configurations(rows)
    expected = {key(c, algorithm=True) for c, _ in first}
    if set(ranked) != expected:
        raise ValueError("An algorithm has no successful three-seed candidate")
    selected = [group[0][2] for group in ranked.values()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, selected)
    print("Selected %d configs; confirmation uses new seeds." % len(selected))


def execute(args):
    if not 0 <= args.worker_index < args.workers:
        raise ValueError("worker-index must be in [0, workers)")
    plan = read_plan(args.plan)
    failures = []
    for index, cfg in enumerate(plan):
        if index % args.workers != args.worker_index:
            continue
        if args.device:
            cfg["device"] = args.device
        result = Path(cfg["output"]) / "summary.json"
        if result.exists():
            old = json.loads(result.read_text())
            if old["status"] == "completed" and key(old["config"]) == key(cfg) and old["config"]["seed"] == cfg["seed"]:
                print("Already complete:", cfg["output"])
                continue
            print("Existing failed/mismatched run; retain it and use a new runs-root for retries:", cfg["output"])
            failures.append(cfg["output"])
            continue
        print("Run %d/%d: %s" % (index + 1, len(plan), cfg["output"]), flush=True)
        try:
            run(Config(**cfg))
        except Exception as exc:
            print("FAILED:", exc, flush=True)
            failures.append(cfg["output"])
    if failures:
        raise SystemExit("%d failed or conflicting runs; see summary.json" % len(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make")
    make.add_argument("--experiment", type=int, choices=[1, 2, 3, 4], required=True)
    make.add_argument("--stage", choices=["search", "shared", "confirm"], default="shared")
    make.add_argument("--base", type=Path)
    make.add_argument("--selected", type=Path)
    make.add_argument("--variants", nargs="+")
    make.add_argument("--methods", nargs="+")
    make.add_argument("--steps", type=int, nargs="+", default=[3, 5, 10])
    make.add_argument("--coefficients", type=float, nargs=3, action="append")
    make.add_argument("--calibration", type=Path)
    make.add_argument("--seeds", type=int, nargs="+")
    make.add_argument("--diagnostics", choices=["none", "sample", "all"], default="sample")
    make.add_argument("--save-history", action="store_true")
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--runs-root", type=Path, required=True)
    make.set_defaults(func=make_plan)
    execute_parser = sub.add_parser("run")
    execute_parser.add_argument("--plan", type=Path, required=True)
    execute_parser.add_argument("--workers", type=int, default=1)
    execute_parser.add_argument("--worker-index", type=int, default=0)
    execute_parser.add_argument("--device")
    execute_parser.set_defaults(func=execute)
    ref = sub.add_parser("refine")
    ref.add_argument("--plan", type=Path, required=True)
    ref.add_argument("--seeds", type=int, nargs=2, default=[1, 2])
    ref.add_argument("--output", type=Path, required=True)
    ref.add_argument("--runs-root", type=Path, required=True)
    ref.set_defaults(func=refine)
    sel = sub.add_parser("select")
    sel.add_argument("--plan", type=Path, required=True)
    sel.add_argument("--refined-plan", type=Path, required=True)
    sel.add_argument("--output", type=Path, required=True)
    sel.set_defaults(func=select)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
