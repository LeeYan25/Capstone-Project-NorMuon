"""Small offline analysis commands for the four research experiments.

Examples:
  python analysis.py summarize --runs runs/Experiment_1 --output runs/exp1_summary
  python analysis.py shape --runs runs/Experiment_4 --output runs/exp4_summary
  python analysis.py spectra --snapshots runs/example/diagnostics --output runs/example/spectra
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from optim import svd_polar
from tables_io import save_tables
from Experiment_2.matrix_accuracy import cv, geometry_decomposition, snapshot_files


def read_runs(paths):
    records = []
    seen = set()
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob("summary.json")) if path.is_dir() else [path]
        for filename in files:
            if filename.resolve() in seen:
                continue
            seen.add(filename.resolve())
            record = json.loads(filename.read_text())
            if "config" not in record:
                config_path = filename.parent / "config.json"
                record["config"] = json.loads(config_path.read_text()) if config_path.exists() else {}
            record["summary_file"] = str(filename)
            records.append(record)
    if not records:
        raise ValueError("No summary.json runs found")
    return records


def summarize(args):
    records = read_runs(args.runs)
    rows = []
    for record in records:
        row = {key: value for key, value in record.items() if key != "config"}
        row.update({"config_" + key: value for key, value in record["config"].items()})
        rows.append(row)
    rows.sort(key=lambda row: row.get("val_acc") if isinstance(row.get("val_acc"), (int, float)) else -math.inf, reverse=True)
    save_tables(args.output, rows)
    completed = sum(row.get("status") == "completed" for row in records)
    (Path(args.output) / "counts.json").write_text(json.dumps({"runs": len(records), "completed": completed,
                                                             "failed_or_incomplete": len(records) - completed}, indent=2))
    aggregate_runs(records, Path(args.output) / "group_statistics.json")
    print(f"Saved {len(rows)} runs to {args.output}/results.csv")


def aggregate_runs(records, output):
    """Aggregate distinct seeds; keep hardware, diagnostics and settings separate."""
    grouped = defaultdict(lambda: defaultdict(list))
    skipped, duplicates = [], []
    for record in records:
        reason = None
        if record.get("status") != "completed":
            reason = "run_not_completed"
        elif record.get("budget_complete") is not True:
            reason = "full_budget_not_confirmed"
        elif record["config"].get("seed") is None:
            reason = "missing_seed"
        if reason:
            skipped.append({"file": record["summary_file"], "reason": reason})
            continue
        config = {key: value for key, value in record["config"].items() if key not in ("seed", "output")}
        metadata_path = Path(record["summary_file"]).parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        environment = {key: metadata.get(key) for key in (
            "device", "gpu", "torch", "cuda", "dtype", "tf32", "compile",
            "split_sha256", "source_sha256", "planned_steps", "diagnostic_run")}
        key = json.dumps({"config": config, "environment": environment}, sort_keys=True)
        grouped[key][record["config"]["seed"]].append(record)
    groups = []
    metrics = ("val_acc", "val_loss", "train_loss", "train_seconds", "optimizer_seconds",
               "eval_seconds", "diagnostic_seconds", "wall_seconds")
    for key, seed_groups in grouped.items():
        accepted = []
        for seed, runs in seed_groups.items():
            if len(runs) > 1:
                duplicates.append({"group": json.loads(key), "seed": seed,
                                   "files": [run["summary_file"] for run in runs],
                                   "action": "exclude_all_runs_for_this_duplicated_seed"})
            else:
                accepted.append(runs[0])
        statistics = {}
        for metric in metrics:
            values = [run[metric] for run in accepted
                      if isinstance(run.get(metric), (int, float)) and math.isfinite(run[metric])]
            statistics[metric] = sample_stats(values) if values else {"n": 0, "mean": None, "std": None}
        groups.append({**json.loads(key), "n": len(accepted),
                       "seeds": [run["config"]["seed"] for run in accepted],
                       "metrics": statistics,
                       "threshold_94": {"reached": sum(run.get("step_to_94") is not None for run in accepted),
                                        "total": len(accepted)}})
    output.write_text(json.dumps({"groups": groups, "duplicates": duplicates, "skipped": skipped,
                                  "accuracy_units": "fraction", "std_definition": "sample_std_ddof_1"}, indent=2))


# Explicit scientific controls: do not mix different hyperparameters/scales in
# a paired factorial contrast. Logging/output paths are intentionally excluded.
PAIR_KEYS = ["model", "variant", "method", "steps", "lr", "aux_lr", "aux_scale", "weight_decay",
             "scale_mode", "beta1", "beta2", "nesterov", "batch_size", "epochs",
             "total_steps", "max_steps", "dtype", "coefficients", "split_seed",
             "epsilon_norm", "epsilon_row", "rms_target", "label_smoothing", "cache"]


def config_key(config, keys):
    return json.dumps({key: config.get(key) for key in keys}, sort_keys=True)


def sample_stats(values):
    return {"n": len(values), "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def shape(args):
    records = read_runs(args.runs)
    grouped = defaultdict(dict)
    modes = ["neither", "tall-only", "wide-only", "both"]
    aliases = {"tall": "tall-only", "wide": "wide-only", "tall_only": "tall-only", "wide_only": "wide-only"}
    skipped, duplicates = [], []
    for record in records:
        config = record["config"]
        mode = str(config.get("row_mode", "")).lower()
        mode = aliases.get(mode, mode)
        if (config.get("model") != "shape" or mode not in modes or record.get("status") != "completed"
                or record.get("budget_complete") is False or record.get("val_acc") is None):
            skipped.append(record["summary_file"])
            continue
        key = (config_key(config, PAIR_KEYS), config.get("seed"))
        if mode in grouped[key]:
            duplicates.append({"seed": key[1], "mode": mode,
                               "files": [grouped[key][mode]["summary_file"], record["summary_file"]]})
        else:
            grouped[key][mode] = record
    if duplicates:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "duplicates.json").write_text(json.dumps(duplicates, indent=2))
        raise ValueError("Duplicate runs for a paired seed/mode: select one experiment root; see duplicates.json")
    paired, incomplete = [], []
    for (key, seed), group in grouped.items():
        if set(group) != set(modes):
            incomplete.append({"config": json.loads(key), "seed": seed, "present": list(group)})
            continue
        factor = 100 if args.accuracy_units == "fraction" else 1
        accuracy = {mode: group[mode]["val_acc"] * factor for mode in modes}
        paired.append({**json.loads(key), "seed": seed,
                       "gain_tall_pp": accuracy["tall-only"] - accuracy["neither"],
                       "gain_wide_pp": accuracy["wide-only"] - accuracy["neither"],
                       "gain_both_pp": accuracy["both"] - accuracy["neither"],
                       "interaction_pp": accuracy["both"] - accuracy["tall-only"] - accuracy["wide-only"] + accuracy["neither"],
                       **{"acc_" + mode + "_pp": value for mode, value in accuracy.items()}})
    save_tables(args.output, paired)
    aggregate = defaultdict(list)
    for row in paired:
        aggregate[config_key(row, PAIR_KEYS)].append(row)
    statistics = []
    for key, group in aggregate.items():
        statistics.append({"config": json.loads(key), **{metric: sample_stats([row[metric] for row in group]) for metric in
                           ("gain_tall_pp", "gain_wide_pp", "gain_both_pp", "interaction_pp")}})
    # Match precision contrasts only when every remaining control is identical.
    cross_keys = [key for key in PAIR_KEYS if key not in ("method", "steps")]
    cross_groups = defaultdict(dict)
    for row in paired:
        method = row.get("method")
        if method == "svd" or (method in ("jordan", "jordan5") and row.get("steps") == 5):
            cross_groups[(config_key(row, cross_keys), row["seed"])]["svd" if method == "svd" else "j5"] = row
    contrasts = []
    for (key, seed), group in cross_groups.items():
        if set(group) == {"j5", "svd"}:
            contrasts.append({**json.loads(key), "seed": seed,
                              "interaction_J5_minus_SVD_pp": group["j5"]["interaction_pp"] - group["svd"]["interaction_pp"],
                              "wide_gain_J5_minus_SVD_pp": group["j5"]["gain_wide_pp"] - group["svd"]["gain_wide_pp"]})
    if contrasts:
        save_tables(Path(args.output) / "precision_contrasts", contrasts)
    report = {"units": "percentage_points", "paired_statistics": statistics, "precision_contrasts": contrasts,
              "incomplete_pairs": incomplete, "skipped_runs": skipped}
    (Path(args.output) / "paired_statistics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {len(paired)} complete seed/method pairs; {len(incomplete)} incomplete pairs retained in metadata")


def spectra(args):
    torch.set_grad_enabled(False)
    rows, tensors = [], []
    for filename in snapshot_files(args.snapshots):
        saved = torch.load(filename, map_location="cpu", weights_only=False)
        for name, state in saved["layers"].items():
            if not isinstance(state, dict):
                state = {"Z": state}
            weight_norm = state["W"].double().norm() if state.get("W") is not None else None
            for key in ("W", "G", "M", "Z", "O", "D"):
                if state.get(key) is None:
                    continue
                matrix = state[key].reshape(state[key].shape[0], -1).to(device=args.device, dtype=torch.float64)
                singular = torch.linalg.svdvals(matrix)
                threshold = max(matrix.shape) * torch.finfo(torch.float64).eps * singular[0]
                rank = int((singular > threshold).sum())
                row = {"snapshot": str(filename), "step": saved["step"], "layer": name, "tensor": key,
                       "m": matrix.shape[0], "n": matrix.shape[1], "rank": rank,
                       "rank_fp32": int((singular > max(matrix.shape) * torch.finfo(torch.float32).eps * singular[0]).sum()),
                       "sigma_max": float(singular[0]), "sigma_min": float(singular[-1]),
                       "row_ms_cv": cv(matrix.square().mean(1)), "rms": float(matrix.square().mean().sqrt()),
                       "norm": float(matrix.norm())}
                if key == "D" and weight_norm is not None:
                    row["update_parameter_norm_ratio"] = float(matrix.norm().cpu() / weight_norm) if weight_norm > 0 else None
                if key == "D" and state.get("O") is not None and saved["layers"].keys() == {"A.weight", "B.weight"}:
                    # Appendix D compares the normalized step to Muon on this same input.
                    o = state["O"].to(device=args.device, dtype=torch.float64)
                    baseline = math.sqrt(max(1, o.shape[0] / o.shape[1])) * o
                    if baseline.norm() > 0:
                        row["direction_change"] = float((matrix - baseline).norm() / baseline.norm())
                rows.append(row)
                tensors.append({"step": saved["step"], "layer": name, "tensor": key, "singular_values": singular.cpu()})
            if state.get("v") is not None:
                values = state["v"].double().flatten()
                rows.append({"step": saved["step"], "layer": name, "tensor": "v", "mean": float(values.mean()),
                             "min": float(values.min()), "max": float(values.max()), "cv": cv(values)})
                tensors.append({"step": saved["step"], "layer": name, "tensor": "v", "values": values})
            if state.get("Z") is not None and state.get("O") is not None:
                z = state["Z"].reshape(state["Z"].shape[0], -1).to(device=args.device, dtype=torch.float64)
                o = state["O"].reshape(state["O"].shape[0], -1).to(device=args.device, dtype=torch.float64)
                q, info = svd_polar(z, return_info=True)
                stats, vectors = geometry_decomposition(o, q, info["rank"])
                rows.append({"step": saved["step"], "layer": name, "tensor": "row_geometry", **stats,
                             "polar_E2": float(torch.linalg.matrix_norm(o - q, ord=2))})
                tensors.append({"step": saved["step"], "layer": name, "tensor": "row_geometry", **vectors})
        print(f"spectra {filename.name}", flush=True)
    save_tables(args.output, rows, tensors, vars(args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("summarize", summarize), ("shape", shape)):
        subparser = commands.add_parser(name)
        subparser.add_argument("--runs", nargs="+", required=True)
        subparser.add_argument("--output", required=True)
        subparser.set_defaults(function=function)
        if name == "shape":
            subparser.add_argument("--accuracy-units", choices=["fraction", "percent"], default="fraction")
    subparser = commands.add_parser("spectra")
    subparser.add_argument("--snapshots", required=True)
    subparser.add_argument("--output", required=True)
    subparser.add_argument("--device", default="cpu")
    subparser.set_defaults(function=spectra)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
