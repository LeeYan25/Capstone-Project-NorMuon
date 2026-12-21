#!/usr/bin/env python3
"""Replay complete real update histories without changing training state.

J5 is evaluated in FP32 on every step, including steps omitted from diagnostics.
Its independent row/column EMAs therefore contain the complete history. Exact
FP64 support polar factors are evaluated only on a small set of sampled steps;
their comparisons use instantaneous statistics, never a sparse-history EMA.
All directions are rescaled to RMS 0.2 after adaptation. Requires the frozen
``optim/polar.py`` in the project root. Compatible with Python 3.8.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import torch


BETA2 = 0.95
EPS_AXIS = 1e-10
RMS_TARGET = 0.2


def load_polar_module():
    source = Path(__file__).resolve().parents[1] / "optim" / "polar.py"
    if not source.is_file():
        raise FileNotFoundError("Frozen polar implementation is required: %s" % source)
    spec = importlib.util.spec_from_file_location("wide_geometry_frozen_polar", str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def equal_rms(matrix):
    rms = matrix.square().mean().sqrt()
    if rms.item() == 0:
        return torch.zeros_like(matrix)
    return matrix * (RMS_TARGET / rms)


def adapt(matrix, axis, statistics):
    # Row means reduce columns (dim=1); column means reduce rows (dim=0).
    dim = 1 if axis == "row" else 0
    moments = matrix.square().mean(dim=dim, keepdim=True)
    denominator = moments if statistics is None else statistics
    return equal_rms(matrix / (denominator.sqrt() + EPS_AXIS))


def cv(values):
    mean = values.mean()
    return float((values.std(unbiased=False) / mean).item()) if mean.item() else 0.0


def geometry(matrix):
    """Scale-free row error and spectra, measured in FP64.

    At Frobenius norm sqrt(m), a full-row-rank exact polar has row Gram I_m.
    Error is ||m XX^T / ||X||_F^2 - I_m||_F / sqrt(m). Zero matrices have
    error 1. Eigenvalues of the FP64 Gram yield singular values; tiny negative
    roundoff eigenvalues are clipped to zero. Input ranks use the actual SVD
    of Z separately and are not inferred from this Gram spectrum.
    """
    x = matrix.double()
    m = x.shape[0]
    gram = x @ x.t()
    f2 = x.square().sum()
    identity = torch.eye(m, dtype=x.dtype, device=x.device)
    scaled_gram = gram * (m / f2) if f2.item() else gram
    values = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt().flip(0)
    scaled_values = values * math.sqrt(m / f2.item()) if f2.item() else values
    metrics = {
        "row_l2_cv": cv(torch.linalg.vector_norm(x, dim=1)),
        "column_l2_cv": cv(torch.linalg.vector_norm(x, dim=0)),
        "rms": float(x.square().mean().sqrt().item()),
        "row_orth_error_frobenius_matched": float(
            (torch.linalg.matrix_norm(scaled_gram - identity) / math.sqrt(m)).item()),
        "singular_max": float(values[0].item()),
        "singular_min": float(values[-1].item()),
        "singular_mean": float(values.mean().item()),
        "scaled_singular_max": float(scaled_values[0].item()),
        "scaled_singular_min": float(scaled_values[-1].item()),
    }
    return metrics, values.cpu().tolist(), scaled_values.cpu().tolist()


def direction_comparison(direction, baseline):
    x, y = direction.double().flatten(), baseline.double().flatten()
    nx, ny = torch.linalg.vector_norm(x), torch.linalg.vector_norm(y)
    if nx.item() and ny.item():
        cosine = float(torch.dot(x, y).div(nx * ny).clamp(-1, 1).item())
    else:
        cosine = 1.0 if nx.item() == ny.item() == 0 else 0.0
    relative = float((torch.linalg.vector_norm(x - y) / ny).item()) if ny.item() else 0.0
    return {"cosine_vs_none": cosine, "relative_difference_vs_none": relative}


def sample_indices(count, points):
    if points >= count:
        return set(range(count))
    if points == 1:
        return {count - 1}
    return {int(round(index * (count - 1) / (points - 1))) for index in range(points)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def plot_records(records, names, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"none": "#6b7280", "row_instant": "#1769aa", "column_instant": "#d46a12",
              "row_ema": "#24894b", "column_ema": "#a4409c"}
    columns = min(3, len(names))
    nrows = int(math.ceil(len(names) / columns))
    for metric, title, filename in [
        ("d_row_l2_cv", "Row L2 norm coefficient of variation", "row-norm-cv.png"),
        ("d_column_l2_cv", "Column L2 norm coefficient of variation", "column-norm-cv.png"),
        ("relative_difference_vs_none", "Relative direction change vs same-polar baseline", "direction-change.png"),
        ("d_row_orth_error_frobenius_matched", "Row orthogonality error at matched Frobenius norm", "row-orthogonality.png"),
    ]:
        fig, axes = plt.subplots(nrows, columns, figsize=(5.2 * columns, 3.7 * nrows), squeeze=False)
        for ax, name in zip(axes.flat, names):
            for variant, color in colors.items():
                subset = [r for r in records if r["layer"] == name and r["polar"] == "j5_fp32"
                          and r["variant"] == variant]
                ax.plot([r["step"] for r in subset], [r[metric] for r in subset],
                        label="J5 " + variant, color=color, linewidth=1.4)
            for variant in ("none", "row_instant", "column_instant"):
                subset = [r for r in records if r["layer"] == name and r["polar"] == "svd_fp64"
                          and r["variant"] == variant]
                ax.plot([r["step"] for r in subset], [r[metric] for r in subset],
                        label="SVD " + variant, color=colors[variant], linestyle="--", marker="o",
                        markersize=3, linewidth=1)
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Training step")
            ax.grid(alpha=0.25)
        for ax in list(axes.flat)[len(names):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
        fig.suptitle(title + " (all final directions RMS = 0.2)", fontsize=13)
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def write_summary(records, metadata, output):
    groups = []
    for method in ("j5_fp32", "svd_fp64"):
        for variant in ("none", "row_instant", "column_instant", "row_ema", "column_ema"):
            selected = [r for r in records if r["polar"] == method and r["variant"] == variant]
            if not selected:
                continue
            group = {"polar": method, "variant": variant, "sample_count": len(selected)}
            for metric in ("d_row_l2_cv", "d_column_l2_cv", "relative_difference_vs_none",
                           "d_row_orth_error_frobenius_matched"):
                group[metric + "_mean"] = sum(r[metric] for r in selected) / len(selected)
                group[metric + "_max"] = max(r[metric] for r in selected)
            groups.append(group)
    svd_baseline = [r for r in records if r["polar"] == "svd_fp64" and r["variant"] == "none"]
    full_rank_row = [r for r in records if r["polar"] == "svd_fp64" and r["variant"] == "row_instant"
                     and r["input_rank_fp64"] == r["rows"]]
    summary = {
        "interpretation": "Offline geometry only. These paired transforms share one baseline training trajectory; they do not establish training benefit.",
        "aggregates": groups,
        "svd_input_rank_deficient_count_fp64": sum(r["input_rank_fp64"] < r["rows"] for r in svd_baseline),
        "svd_input_rank_deficient_count_fp32": sum(r["input_rank_fp32"] < r["rows"] for r in svd_baseline),
        "full_row_rank_svd_row_instant_count": len(full_rank_row),
        "full_row_rank_svd_row_instant_max_relative_difference": max(
            (r["relative_difference_vs_none"] for r in full_rank_row), default=None),
    }
    write_json(output / "summary.json", summary)
    lines = ["# 宽矩阵归一化：离线几何对照", "",
             "这些结果比较同一条训练轨迹上的更新变换，只说明几何变化，不能据此宣称训练收益。", "",
             "- 轨迹长度：%s 步；层数：%s。" % (metadata["processed_steps"], len(metadata["layers"])),
             "- J5：FP32，每一步均更新独立的行／列 EMA（β₂ = 0.95），没有跳过未输出诊断的步。",
             "- 精确参考：FP64 support SVD，仅在 %s 个采样步比较即时归一化；未计算 SVD EMA。" % len(metadata["svd_steps"]),
             "- 所有非零方向最终 RMS = 0.2；epsilon = 1e-10。即时归一化相当于 β₂ = 0。",
             "- 行统计 mean(dim=1)，列统计 mean(dim=0)；EMA 从零开始且不作 bias correction，与训练实现一致。",
             "- 行正交误差为 ‖m DDᵀ / ‖D‖²_F − I‖_F / √m，消除了整体更新幅度的影响。",
             "- 输入秩由 Z 的 FP64 SVD 判定，分别使用 FP64／FP32 容差；只有 SVD 采样步报告输入秩。",
             "- O／D 谱来自 FP64 Gram 的特征值，微小负值截为零；输入秩不使用此近似谱。", "",
             "以下平均数等权汇总各层及其诊断步；J5 与 SVD 采样密度不同，应在同层同一步做直接比较。", "",
             "| Polar | 归一化 | 行范数 CV | 列范数 CV | 相对方向差 | 行正交误差 |",
             "|---|---|---:|---:|---:|---:|"]
    for group in groups:
        lines.append("| %s | %s | %.5g | %.5g | %.5g | %.5g |" % (
            group["polar"], group["variant"], group["d_row_l2_cv_mean"], group["d_column_l2_cv_mean"],
            group["relative_difference_vs_none_mean"], group["d_row_orth_error_frobenius_matched_mean"]))
    lines += ["", "FP64 SVD 输入秩不足的矩阵：%d / %d；FP32 容差下：%d / %d。" % (
        summary["svd_input_rank_deficient_count_fp64"], len(svd_baseline),
        summary["svd_input_rank_deficient_count_fp32"], len(svd_baseline)), "",
        "详表：`diagnostics.csv`；完整谱：`spectra.jsonl`；参数及采样步：`metadata.json`。", "",
        "![行范数 CV](row-norm-cv.png)", "", "![列范数 CV](column-norm-cv.png)", "",
        "![方向变化](direction-change.png)", "", "![行正交误差](row-orthogonality.png)", ""]
    (output / "README.md").write_text("\n".join(lines))


@torch.no_grad()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    polar_module, source = load_polar_module()
    history, output = Path(args.history).resolve(), Path(args.output).resolve()
    if history == output or history in output.parents or output in history.parents:
        raise ValueError("Output and input history must be separate, non-nested directories")
    files = sorted(list(history.glob("step*.pt")) + list(history.glob("step*.pth")))
    if len(files) != args.expected_steps:
        raise ValueError("Expected complete history of %d snapshots; found %d" % (args.expected_steps, len(files)))
    svd_indices = sample_indices(len(files), args.svd_points)
    diagnostic_indices = {0, len(files) - 1} | {i for i in range(len(files)) if (i + 1) % args.stride == 0} | svd_indices
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "running", "history": str(history), "expected_steps": args.expected_steps,
        "processed_steps": 0, "device": args.device, "threads": args.threads,
        "beta2_ema": BETA2, "beta2_instant": 0.0, "eps_axis": EPS_AXIS, "rms_target": RMS_TARGET,
        "polar_j5": {"dtype": "float32", "method": "jordan", "steps": 5, "eps_norm": 1e-7},
        "polar_reference": {"dtype": "float64", "method": "support_svd", "ema": False,
                            "scope": "Instantaneous transforms on sampled steps only"},
        "ema_scope": "J5 only, every history step, independent zero-initialized buffers per layer and axis; no bias correction",
        "rank_scope": "Input Z FP64 SVD on reference sampling steps only; FP64 and FP32 rank thresholds",
        "spectrum_method": "FP64 row-Gram eigvalsh, negative roundoff eigenvalues clipped to zero",
        "zero_direction_convention": "RMS stays zero; CV=0, zero-vs-zero cosine=1 and relative difference=0",
        "frozen_polar_path": str(source), "frozen_polar_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "diagnostic_steps": [], "svd_steps": [], "layers": {}, "input_files": [p.name for p in files],
        "interpretation": "Same-input offline geometry, not an estimate of training benefit",
    }
    write_json(output / "metadata.json", metadata)
    buffers, records, names = {}, [], None
    with (output / "spectra.jsonl").open("w") as spectra_stream:
        for index, filename in enumerate(files):
            snapshot = torch.load(str(filename), map_location="cpu", weights_only=True)
            step = int(snapshot["step"])
            if step != index + 1:
                raise ValueError("History must start at step 1 and be contiguous: %s has step %s" % (filename.name, step))
            layers = snapshot["layers"]
            if names is None:
                names = sorted(layers)
                if not names:
                    raise ValueError("History contains no layers")
            if sorted(layers) != names:
                raise ValueError("Layer set changed at step %d" % step)
            selected = index in diagnostic_indices
            reference_selected = index in svd_indices
            if selected:
                metadata["diagnostic_steps"].append(step)
            if reference_selected:
                metadata["svd_steps"].append(step)
            for name in names:
                z = layers[name]["Z"].detach().to(device=args.device, dtype=torch.float32)
                if z.ndim != 2 or z.shape[0] > z.shape[1] or not torch.isfinite(z).all().item():
                    raise ValueError("Expected finite 2D wide matrix for %s at step %d" % (name, step))
                if name not in buffers:
                    buffers[name] = {"row": torch.zeros_like(z[:, :1]), "column": torch.zeros_like(z[:1, :])}
                    metadata["layers"][name] = list(z.shape)
                if list(z.shape) != metadata["layers"][name]:
                    raise ValueError("Matrix shape changed for %s" % name)
                orthogonal = polar_module.polar(z, method="jordan", steps=5, eps_norm=1e-7)
                for axis, dim in (("row", 1), ("column", 0)):
                    buffers[name][axis].lerp_(orthogonal.square().mean(dim=dim, keepdim=True), 1 - BETA2)
                if not selected:
                    continue
                reference, info = (polar_module.svd_polar(z.double(), return_info=True)
                                   if reference_selected else (None, None))
                common = {"step": step, "layer": name, "rows": z.shape[0], "columns": z.shape[1],
                          "input_rank_fp64": info["rank"] if info else None,
                          "input_rank_fp32": info["rank_fp32"] if info else None,
                          "input_rank_threshold_fp64": info["threshold"] if info else None}
                for method, o in (("j5_fp32", orthogonal), ("svd_fp64", reference)):
                    if o is None:
                        continue
                    baseline = equal_rms(o)
                    directions = [("none", "none", None, baseline),
                                  ("row_instant", "row", 0.0, adapt(o, "row", None)),
                                  ("column_instant", "column", 0.0, adapt(o, "column", None))]
                    if method == "j5_fp32":
                        directions.extend((axis + "_ema", axis, BETA2, adapt(o, axis, buffers[name][axis]))
                                          for axis in ("row", "column"))
                    o_metrics, o_values, o_scaled = geometry(o)
                    spectra_stream.write(json.dumps(dict(common, polar=method, stage="O", variant="none",
                                                         singular_values=o_values, scaled_singular_values=o_scaled)) + "\n")
                    if method == "svd_fp64":
                        spectra_stream.write(json.dumps(dict(common, polar=method, stage="Z", variant="input",
                                                             singular_values=info["singular_values"].cpu().tolist())) + "\n")
                    for variant, axis, beta2, direction in directions:
                        d_metrics, d_values, d_scaled = geometry(direction)
                        record = dict(common, polar=method, variant=variant, axis=axis, beta2=beta2,
                                      ema_updates=step if beta2 == BETA2 else 0)
                        record.update({"o_" + key: value for key, value in o_metrics.items()})
                        record.update({"d_" + key: value for key, value in d_metrics.items()})
                        record.update(direction_comparison(direction, baseline))
                        records.append(record)
                        spectra_stream.write(json.dumps(dict(common, polar=method, stage="D", variant=variant,
                                                             singular_values=d_values, scaled_singular_values=d_scaled)) + "\n")
            metadata["processed_steps"] = step
            if selected:
                metadata["elapsed_seconds"] = time.monotonic() - start
                write_json(output / "metadata.json", metadata)
                spectra_stream.flush()
                print("geometry step %d/%d; records=%d; elapsed=%.1fs" % (
                    step, len(files), len(records), metadata["elapsed_seconds"]), flush=True)
    with (output / "diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plot_records(records, names, output)
    write_summary(records, metadata, output)
    metadata.update(status="complete", elapsed_seconds=time.monotonic() - start, diagnostic_records=len(records))
    write_json(output / "metadata.json", metadata)
    print("Complete: %s (%.1fs)" % (output, metadata["elapsed_seconds"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stride", type=int, default=11)
    parser.add_argument("--expected-steps", type=int, default=176)
    parser.add_argument("--svd-points", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.stride, args.expected_steps, args.svd_points, args.threads) < 1:
        parser.error("stride, expected-steps, svd-points and threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
