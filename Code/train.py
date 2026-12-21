"""One CIFAR-10 run. See README.md for the protocol and runnable commands.

No compile/AMP/DDP: the experiments share FP32, model/data seeds, and schedules.
Official source files are preserved; optim/ contains the documented adaptations.
"""
import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data import DEFAULT_CACHE, load_loaders
from models import CifarNet, ShapeCNN
from optim import MatrixOptimizer


@dataclass
class Config:
    model: str = "airbench"
    variant: str = "normuon"
    method: str = "jordan"
    steps: object = None
    coefficients: object = None
    row_mode: str = "both"
    normalization_axis: str = "row"
    scale_mode: object = None
    beta1: object = None
    beta2: float = 0.95
    lr: float = 0.02
    aux_scale: float = 1.0
    aux_lr: float = 0.0017320508
    weight_decay: float = 0.0
    epochs: object = None
    batch_size: object = None
    seed: int = 1000
    device: str = "cuda"
    cache: str = str(DEFAULT_CACHE)
    output: str = "runs/single"
    eval_every: object = None
    diagnostics: str = "sample"
    save_history: bool = False
    max_steps: object = None  # Short smoke runs only; does not change the LR schedule.
    label_smoothing: float = 0.2

    def resolved(self):
        if self.model not in ("airbench", "shape"):
            raise ValueError("model must be airbench or shape")
        if self.steps is None:
            self.steps = 3 if self.variant == "airbench" else 5
        if self.beta1 is None:
            self.beta1 = 0.6 if self.variant == "airbench" else 0.95
        if self.epochs is None:
            self.epochs = 8 if self.model == "airbench" else 30
        if self.batch_size is None:
            self.batch_size = 2000 if self.model == "airbench" else 512
        if self.diagnostics not in ("none", "sample", "all"):
            raise ValueError("diagnostics must be none, sample or all")
        if self.normalization_axis not in ("row", "column"):
            raise ValueError("normalization_axis must be row or column")
        if self.epochs <= 0 or self.batch_size <= 0 or self.lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.eval_every is not None and self.eval_every <= 0:
            raise ValueError("eval_every must be positive")
        return self


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def cpu_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [cpu_tree(v) for v in obj]
    return obj


def state_bytes(optimizers):
    def count(obj):
        if torch.is_tensor(obj):
            return obj.numel() * obj.element_size()
        if isinstance(obj, dict):
            return sum(count(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(count(v) for v in obj)
        return 0
    return sum(count(opt.state) for opt in optimizers)


def build_optimizers(model, cfg):
    targets = list(model.target_named_parameters())
    target_ids = {id(p) for _, p in targets}
    if cfg.variant == "adamw":
        primary = torch.optim.AdamW([p for _, p in targets], lr=cfg.lr,
                                    weight_decay=cfg.weight_decay, betas=(.9, .95), eps=1e-8)
    else:
        primary = MatrixOptimizer(
            targets, variant=cfg.variant, lr=cfg.lr, weight_decay=cfg.weight_decay,
            method=cfg.method, steps=cfg.steps, coefficients=cfg.coefficients,
            beta1=cfg.beta1, beta2=cfg.beta2, scale_mode=cfg.scale_mode,
            row_mode=cfg.row_mode, batch_size=cfg.batch_size,
            normalization_axis=cfg.normalization_axis)
    if cfg.model == "airbench":
        # CE is a mean: B times the source SGD learning rates, with matching L2.
        bias_lr = cfg.aux_scale * cfg.batch_size * .053
        head_lr = cfg.aux_scale * cfg.batch_size * .67
        if min(bias_lr, head_lr) <= 0:
            raise ValueError("aux_scale must be positive")
        bn_biases = [m.bias for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        groups = [dict(params=[model.whiten.bias], lr=bias_lr, name="whiten"),
                  dict(params=bn_biases, lr=bias_lr, name="bn_bias"),
                  dict(params=[model.head.weight], lr=head_lr, name="head")]
        for group in groups:
            group["weight_decay"] = (2e-6 * cfg.batch_size) / group["lr"]
        auxiliary = torch.optim.SGD(groups, momentum=.85, nesterov=True)
    else:
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.requires_grad and id(p) not in target_ids:
                (no_decay if p.ndim <= 1 or name.endswith("bias") else decay).append(p)
        auxiliary = torch.optim.AdamW([
            dict(params=decay, weight_decay=.01), dict(params=no_decay, weight_decay=0.)],
            lr=cfg.aux_lr, betas=(.9, .95), eps=1e-8)
    covered = [id(p) for opt in (primary, auxiliary) for g in opt.param_groups for p in g["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(covered) != len(set(covered)) or set(covered) != expected:
        raise ValueError("Parameter groups must cover every trainable parameter exactly once")
    for opt in (primary, auxiliary):
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return primary, auxiliary


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss, correct, count = 0., 0, 0
    for images, labels in loader:
        logits = model(images)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
    return {"acc": correct / count, "loss": loss / count}


def run(cfg):
    cfg = cfg.resolved()
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu for a small check, or run on a GPU host")
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        raise FileExistsError("Run directory already used: %s. Choose a new --output." % out)
    write_json(out / "config.json", asdict(cfg))
    summary = {"status": "running", "config": asdict(cfg), "run_dir": str(out.resolve())}
    wall_start = time.perf_counter()
    try:
        seed_everything(cfg.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model = (CifarNet() if cfg.model == "airbench" else ShapeCNN()).to(device)
        model = model.to(memory_format=torch.channels_last)
        train_loader, val_loader, _ = load_loaders(
            cfg.cache, batch_size=cfg.batch_size, device=str(device), seed=cfg.seed + 10000)
        if len(train_loader) == 0:
            raise ValueError("batch_size exceeds the training subset")
        if cfg.model == "airbench":
            model.init_whiten(train_loader.normalized_images[:5000])
        primary, auxiliary = build_optimizers(model, cfg)
        optimizers = (primary, auxiliary)
        total_steps = cfg.epochs * len(train_loader)
        stop_step = min(total_steps, cfg.max_steps or total_steps)
        whiten_steps = 3 * len(train_loader)
        eval_every = cfg.eval_every or (11 if cfg.model == "airbench" else len(train_loader))
        diagnostic_steps = {max(1, math.ceil(f * total_steps)) for f in (.01, .1, .3, .5, .7, .9, 1.)}
        if cfg.max_steps:
            diagnostic_steps.add(stop_step)
        torch.save(cpu_tree({"model": model.state_dict(), "seed": cfg.seed}), out / "initial.pt")
        source_dir = Path(__file__).resolve().parent
        paths = [source_dir / name for name in ("train.py", "models.py", "data.py", "muon.py", "normuon.py")]
        paths += list((source_dir / "optim").glob("*.py"))
        write_json(out / "metadata.json", {
            "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "dtype": "float32", "tf32": False, "compile": False,
            "split_sha256": train_loader.split_sha256,
            "diagnostic_run": cfg.diagnostics != "none" or cfg.save_history,
            "planned_steps": total_steps, "whiten_steps": whiten_steps if cfg.model == "airbench" else None,
            "source_sha256": {str(p.relative_to(source_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        })
        train_seconds = optimizer_seconds = eval_seconds = diagnostic_seconds = 0.
        loss_total = samples_total = 0
        step_to_94 = train_time_to_94 = wall_time_to_94 = None
        step = 0
        targets = list(model.target_named_parameters())
        with (out / "metrics.jsonl").open("w") as log:
            for epoch in range(cfg.epochs):
                iterator = iter(train_loader)
                for _ in range(len(train_loader)):
                    synchronize(device)
                    tick = time.perf_counter()
                    # First next() includes this epoch's crop/flip/shuffle cost.
                    images, labels = next(iterator)
                    synchronize(device)
                    train_seconds += time.perf_counter() - tick
                    full_capture = cfg.diagnostics == "all" or (cfg.diagnostics == "sample" and step + 1 in diagnostic_steps)
                    if isinstance(primary, MatrixOptimizer):
                        primary.capture = full_capture
                        primary.capture_z_only = cfg.save_history and not full_capture
                    model.train()
                    synchronize(device)
                    tick = time.perf_counter()
                    for opt in optimizers:
                        for group in opt.param_groups:
                            end = whiten_steps if group.get("name") == "whiten" else total_steps
                            group["lr"] = group["initial_lr"] * max(0., 1 - step / end)
                    model.zero_grad(set_to_none=True)
                    if cfg.model == "airbench" and step == whiten_steps:
                        model.whiten.bias.requires_grad_(False)
                        model.whiten.bias.grad = None
                    if cfg.model == "airbench":
                        logits = model(images, whiten_bias_grad=step < whiten_steps)
                    else:
                        logits = model(images)
                    loss = F.cross_entropy(logits, labels, label_smoothing=cfg.label_smoothing)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite training loss at step %d" % (step + 1))
                    loss.backward()
                    adam_before = {}
                    if full_capture and cfg.variant == "adamw":
                        adam_before = {name: {"W": p.detach().clone(), "G": p.grad.detach().clone()}
                                       for name, p in targets if p.grad is not None}
                    if device.type == "cuda":
                        event_start, event_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        event_start.record(torch.cuda.current_stream(device))
                    opt_tick = time.perf_counter()
                    for opt in optimizers:
                        opt.step()
                    if device.type == "cuda":
                        event_end.record(torch.cuda.current_stream(device))
                        event_end.synchronize()
                        optimizer_seconds += event_start.elapsed_time(event_end) / 1000.
                    else:
                        optimizer_seconds += time.perf_counter() - opt_tick
                    loss_total += loss.item() * len(labels)
                    samples_total += len(labels)
                    synchronize(device)
                    train_seconds += time.perf_counter() - tick
                    step += 1
                    if full_capture or cfg.save_history:
                        tick = time.perf_counter()
                        if isinstance(primary, MatrixOptimizer):
                            layers = primary.last_diagnostics
                        else:
                            layers = adam_before
                            for name, p in targets:
                                if name in layers:
                                    entry = layers[name]
                                    lr = primary.param_groups[0]["lr"]
                                    entry["D"] = (entry["W"] * (1 - lr * cfg.weight_decay) - p.detach()) / lr
                                    entry["M"] = primary.state[p]["exp_avg"]
                        if full_capture:
                            (out / "diagnostics").mkdir(exist_ok=True)
                            torch.save(cpu_tree({"step": step, "layers": layers}), out / "diagnostics" / ("step%06d.pt" % step))
                        if cfg.save_history and isinstance(primary, MatrixOptimizer):
                            (out / "history").mkdir(exist_ok=True)
                            torch.save(cpu_tree({"step": step, "layers": {n: {"Z": d["Z"]} for n, d in layers.items()}}),
                                       out / "history" / ("step%06d.pt" % step))
                        if isinstance(primary, MatrixOptimizer):
                            primary.last_diagnostics.clear()
                        synchronize(device)
                        diagnostic_seconds += time.perf_counter() - tick
                    if step % eval_every == 0 or step == stop_step:
                        tick = time.perf_counter()
                        metrics = evaluate(model, val_loader)
                        synchronize(device)
                        eval_seconds += time.perf_counter() - tick
                        if not all(math.isfinite(v) for v in metrics.values()):
                            raise FloatingPointError("nonfinite validation result")
                        wall = time.perf_counter() - wall_start
                        if metrics["acc"] >= .94 and step_to_94 is None:
                            step_to_94, train_time_to_94, wall_time_to_94 = step, train_seconds, wall
                        row = dict(step=step, epoch=epoch + 1, train_loss=loss_total / samples_total,
                                   val_acc=metrics["acc"], val_loss=metrics["loss"], train_seconds=train_seconds,
                                   optimizer_seconds=optimizer_seconds, wall_seconds=wall)
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print("step %d/%d  loss %.4f  val %.2f%%  train %.2fs" %
                              (step, total_steps, row["train_loss"], 100 * row["val_acc"], train_seconds), flush=True)
                    if step >= stop_step:
                        break
                if step >= stop_step:
                    break
        synchronize(device)
        summary.update(status="completed", **row, eval_seconds=eval_seconds,
                       diagnostic_seconds=diagnostic_seconds, steps_completed=step,
                       step_to_94=step_to_94, train_time_to_94=train_time_to_94, wall_time_to_94=wall_time_to_94,
                       budget_complete=step == total_steps,
                       state_bytes=state_bytes(optimizers),
                       peak_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        torch.save(cpu_tree({"config": asdict(cfg), "model": model.state_dict(),
                             "optimizers": [opt.state_dict() for opt in optimizers], "step": step,
                             "loader": train_loader.state_dict(), "torch_rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                             "summary": summary}), out / "final.pt")
        summary["wall_seconds"] = time.perf_counter() - wall_start
        write_json(out / "summary.json", summary)
        return summary
    except Exception as exc:
        summary.update(status="failed", error=str(exc), wall_seconds=time.perf_counter() - wall_start)
        write_json(out / "summary.json", summary)
        raise


def evaluate_checkpoint(checkpoint, device, cache, test=False):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**saved["config"]).resolved()
    seed_everything(cfg.seed)
    model = (CifarNet() if cfg.model == "airbench" else ShapeCNN()).to(device)
    model.load_state_dict(saved["model"])
    model = model.to(memory_format=torch.channels_last)
    _, val, test_loader = load_loaders(cache or cfg.cache, batch_size=cfg.batch_size,
                                     device=device, seed=cfg.seed + 10000, include_test=test)
    result = evaluate(model, test_loader if test else val)
    result.update(split="test" if test else "validation", checkpoint=str(checkpoint))
    path = Path(checkpoint).parent / ("test.json" if test else "validation.json")
    if path.exists():
        raise FileExistsError("Evaluation already saved: %s" % path)
    write_json(path, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--test", action="store_true", help="Explicit final test-set evaluation of a frozen checkpoint")
    for name in ("model", "variant", "method", "row_mode", "normalization_axis", "scale_mode", "device", "cache", "output", "diagnostics"):
        parser.add_argument("--" + name.replace("_", "-"), default=None)
    for name in ("steps", "seed", "epochs", "batch_size", "eval_every", "max_steps"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    for name in ("lr", "aux_scale", "aux_lr", "weight_decay", "beta1", "beta2", "label_smoothing"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=None)
    parser.add_argument("--coefficients", type=float, nargs=3, default=None, metavar=("A", "B", "C"))
    parser.add_argument("--save-history", action="store_true", default=None)
    args = parser.parse_args()
    if args.evaluate_checkpoint:
        evaluate_checkpoint(args.evaluate_checkpoint, args.device or "cuda", args.cache, args.test)
        return
    if args.test:
        parser.error("--test requires --evaluate-checkpoint; testing never runs during tuning")
    values = json.loads(args.config.read_text()) if args.config else {}
    names = {f.name for f in fields(Config)}
    values.update({k: v for k, v in vars(args).items() if k in names and v is not None})
    run(Config(**values))


if __name__ == "__main__":
    main()
