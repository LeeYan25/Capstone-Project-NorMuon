"""Experiment 2: compare polar maps on identical synthetic or saved training inputs.

Run from the project directory with ``python Experiment_2/matrix_accuracy.py --help``.
Saved snapshots use {step, layers: {name: {Z, ...}}}; Z is the actual input to P.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optim import polar, svd_polar
from tables_io import save_tables


AIRBENCH_SHAPES = [(64, 216), (64, 576), (256, 576), (256, 2304)]
CUBIC_STEPS = [3, 5, 10, 15, 20, 30, 40, 50, 60]


def cv(x):
    mean = x.mean()
    return float(x.std(correction=0) / mean) if mean > 0 else None


def cosine(x, y):
    denominator = x.norm() * y.norm()
    return float((x * y).sum() / denominator) if denominator > 0 else None


def relative_error(x, reference):
    denominator = reference.norm()
    return float((x - reference).norm() / denominator) if denominator > 0 else None


def geometry_decomposition(o, q, rank):
    """Population-variance identity; row energy means squared row norm here."""
    o, q = o.double(), q.double()
    energy = o.square().sum(1)
    leverage = q.square().sum(1)
    if rank == 0:
        return {"rank": 0}, {"energy": energy.cpu(), "leverage": leverage.cpu()}
    alpha = o.square().sum() / rank
    residual = energy - alpha * leverage
    centered_l = leverage - leverage.mean()
    centered_e = residual - residual.mean()
    variance = energy.var(correction=0)
    geometry = alpha.square() * leverage.var(correction=0)
    approximation = residual.var(correction=0)
    cross = 2 * alpha * (centered_l * centered_e).mean()
    stats = {
        "rank": rank, "alpha": float(alpha), "row_energy_cv": cv(energy),
        "geometry_cv": cv(leverage), "energy_variance": float(variance),
        "geometry_variance": float(geometry), "residual_variance": float(approximation),
        "cross_covariance": float(cross),
        "variance_identity_error": float((variance - geometry - approximation - cross).abs()),
        "residual_sum": float(residual.sum()), "leverage_sum": float(leverage.sum()),
    }
    vectors = {"energy": energy.cpu(), "leverage": leverage.cpu(), "residual": residual.cpu()}
    return stats, vectors


def controlled_matrix(m, n, kappa, generator, rank=None):
    rank = min(m, n) if rank is None else rank
    u = torch.linalg.qr(torch.randn(m, rank, generator=generator, dtype=torch.float64)).Q
    v = torch.linalg.qr(torch.randn(n, rank, generator=generator, dtype=torch.float64)).Q
    singular = torch.logspace(0, -math.log10(kappa), rank, dtype=torch.float64)
    return (u * singular) @ v.T


def synthetic_inputs(shapes, seeds):
    for seed in seeds:
        for m, n in shapes:
            generator = torch.Generator().manual_seed(seed)
            gaussian = torch.randn(m, n, generator=generator, dtype=torch.float64)
            half_rank = torch.zeros_like(gaussian)
            rank = max(1, min(m, n) // 2)
            half_rank[:rank] = controlled_matrix(rank, n, 100, generator)
            cases = {"gaussian": gaussian, "zero": torch.zeros_like(gaussian),
                     "small_norm": gaussian / gaussian.norm() * 1e-10,
                     "half_rank": half_rank}
            for kappa in (1, 100, 10000):
                cases[f"spectrum_{kappa}"] = controlled_matrix(m, n, kappa, generator)
            for case, z in cases.items():
                yield {"source": "synthetic", "case": case, "seed": seed,
                       "layer": f"{m}x{n}", "step": 0}, z


def snapshot_files(path):
    path = Path(path)
    files = sorted(path.glob("step*.pt")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No step*.pt snapshots in {path}")
    return files


def snapshot_inputs(path, require_history=False):
    previous = {}
    for filename in snapshot_files(path):
        saved = torch.load(filename, map_location="cpu", weights_only=False)
        step = int(saved["step"])
        for name, state in saved["layers"].items():
            z = state.get("Z") if isinstance(state, dict) else state
            if z is None:
                continue
            if require_history and step != previous.get(name, 0) + 1:
                raise ValueError(f"{name}: complete Z history must start at step 1 and have no gaps; got {step}")
            previous[name] = step
            yield {"source": "training", "case": "snapshot", "seed": None,
                   "layer": name, "step": step, "snapshot": str(filename)}, z.reshape(z.shape[0], -1)


def timed_call(function, warmup, repeats, device):
    if repeats == 0:
        return None
    for _ in range(warmup):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000 / repeats


def official_update(o, v, beta2=0.95, eps_row=1e-10):
    """Replay only the post-polar part; momentum/Nesterov is already inside saved Z."""
    v.lerp_(o.square().mean(1, keepdim=True), 1 - beta2)
    normalized = o / (v.sqrt() + eps_row)
    restored = normalized * (o.norm() / (normalized.norm() + eps_row))
    return restored * math.sqrt(max(1, o.shape[0] / o.shape[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/matrix_accuracy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--shapes", nargs="+", default=[f"{m}x{n}" for m, n in AIRBENCH_SHAPES])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--methods", nargs="+", choices=["jordan", "cubic", "quintic", "custom", "svd"], default=["jordan", "cubic", "svd"])
    parser.add_argument("--steps", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--coefficients", nargs=3, type=float)
    parser.add_argument("--snapshots", nargs="+", help="One or more directories of diagnostic or complete history step*.pt files (one run per directory)")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--replay-history", action="store_true", help="Replay independent row EMA per method; requires complete saved Z history")
    parser.add_argument("--calibrate", action="store_true", help="Select smallest cubic K meeting tolerance on every nonzero training input")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timing-repeats", type=int, default=20)
    parser.add_argument("--epsilon-norm", type=float, default=1e-7)
    parser.add_argument("--beta2", type=float, default=0.95)
    args = parser.parse_args()
    if args.skip_synthetic and not args.snapshots:
        parser.error("--skip-synthetic requires --snapshots")
    if (args.replay_history or args.calibrate) and not args.snapshots:
        parser.error("Replay/calibration requires --snapshots")
    if "custom" in args.methods and args.coefficients is None:
        parser.error("custom requires --coefficients a b c")
    if args.coefficients is not None and "custom" not in args.methods:
        args.methods.append("custom")
    if args.timing_repeats < 0 or args.warmup < 0 or min(args.steps) < 1:
        parser.error("Invalid iteration/timing count")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    shapes = [tuple(map(int, text.lower().split("x"))) for text in args.shapes]
    configurations = [(method, k) for method in args.methods for k in ([0] if method == "svd" else args.steps)]
    if args.calibrate:
        configurations += [("cubic", k) for k in CUBIC_STEPS]
    configurations = list(dict.fromkeys(configurations))
    sources = []
    if not args.skip_synthetic:
        sources.append(synthetic_inputs(shapes, args.seeds))
    if args.snapshots:
        sources.extend(snapshot_inputs(path, args.replay_history) for path in args.snapshots)
    rows, spectra, states, reference_states = [], [], {}, {}
    calibration_errors = {k: [] for k in CUBIC_STEPS}
    for source in sources:
        # Each directory is an independent training run with zero initial EMA.
        states.clear()
        reference_states.clear()
        for metadata, raw in source:
            z = raw.to(device=device, dtype=dtype)
            q, info = svd_polar(z.double(), return_info=True)
            rank = info["rank"]
            input_spectrum = info["singular_values"].cpu()
            x0 = z.T if z.shape[0] > z.shape[1] else z
            x0 = x0 / (x0.norm() + args.epsilon_norm)
            normalized_spectrum = torch.linalg.svdvals(x0.double()).cpu()
            reference_d = None
            if args.replay_history and metadata["source"] == "training":
                # FP64 SVD reference has its own complete-history row state.
                ref_v = reference_states.setdefault(metadata["layer"], torch.zeros(q.shape[0], 1, device=device, dtype=torch.float64))
                reference_d = official_update(q, ref_v, args.beta2)
            for method, steps in configurations:
                row = {**metadata, "method": method, "iterations": steps, "dtype": args.dtype,
                       "m": z.shape[0], "n": z.shape[1], "rank": rank, "rank_fp32": info["rank_fp32"]}
                try:
                    function = lambda: polar(z, method=method, steps=steps,
                                             coefficients=args.coefficients if method == "custom" else None,
                                             eps_norm=args.epsilon_norm)
                    o = function()
                    if not torch.isfinite(o).all():
                        raise FloatingPointError("nonfinite polar output")
                    error = o.double() - q
                    row.update(status="completed", E2=float(torch.linalg.matrix_norm(error, ord=2)),
                               EF=float(error.norm() / math.sqrt(rank)) if rank else None,
                               output_norm=float(o.norm()), row_ms_cv=cv(o.double().square().mean(1)),
                               kernel_ms=timed_call(function, args.warmup, args.timing_repeats, device))
                    geo, vectors = geometry_decomposition(o, q, rank)
                    row.update(geo)
                    saved = {**metadata, "method": method, "iterations": steps,
                             "Z_singular": input_spectrum, "X0_singular": normalized_spectrum,
                             "O_singular": torch.linalg.svdvals(o.double()).cpu(), **vectors}
                    if reference_d is not None:
                        key = (metadata["layer"], method, steps)
                        v = states.setdefault(key, torch.zeros(o.shape[0], 1, device=device, dtype=dtype))
                        d = official_update(o, v, args.beta2)
                        row.update(update_rms=float(d.square().mean().sqrt()), update_norm=float(d.norm()),
                                   update_cosine_svd=cosine(d.double(), reference_d), update_relative_svd=relative_error(d.double(), reference_d))
                        d_singular = torch.linalg.svdvals(d.double()).cpu()
                        saved.update(D_singular=d_singular, D_singular_descaled=d_singular / d_singular.square().mean().sqrt() if d_singular.norm() else d_singular,
                                     v=v.cpu().clone())
                    spectra.append(saved)
                except (RuntimeError, FloatingPointError) as error:
                    row.update(status="failed", error=str(error))
                if args.calibrate and method == "cubic" and steps in calibration_errors and metadata["source"] == "training" and rank:
                    calibration_errors[steps].append({**metadata, "E2": row.get("E2", float("inf"))})
                rows.append(row)
            print(f"{metadata['source']} {metadata['layer']} step={metadata['step']} case={metadata['case']}", flush=True)
    save_tables(args.output, rows, spectra, vars(args))
    if args.calibrate:
        candidates = [k for k in CUBIC_STEPS if calibration_errors[k] and all(r["E2"] <= args.tolerance for r in calibration_errors[k])]
        k = min(candidates) if candidates else 60
        result = {"Kc": k, "steps": k, "calibrated": bool(candidates), "tolerance": args.tolerance,
                  "matrix_count": len(calibration_errors[k]),
                  "failures": [r for r in calibration_errors[k] if r["E2"] > args.tolerance],
                  "worst_E2": {str(k): max((r["E2"] for r in values), default=None) for k, values in calibration_errors.items()}}
        (Path(args.output) / "calibration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
