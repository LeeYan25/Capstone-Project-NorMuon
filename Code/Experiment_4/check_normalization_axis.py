"""Focused CPU checks for the post-polar row/column normalization ablation.

Run from any directory with the project's PyTorch environment. The JSON output
is a small, reproducible correctness record; no training data or GPU is needed.
"""

import copy
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optim.optimizers import MatrixOptimizer, row_adapt


DTYPE = torch.float64


def close(actual, expected, *, atol=1e-10, rtol=1e-10):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def one_step(matrix, variant, axis="row", row_mode="both"):
    parameter = torch.nn.Parameter(torch.zeros_like(matrix))
    optimizer = MatrixOptimizer(
        [("matrix", parameter)], variant=variant, normalization_axis=axis,
        row_mode=row_mode, method="svd", beta1=0, beta2=0,
        eps_row=1e-12, capture=True,
    )
    parameter.grad = matrix.clone()
    optimizer.step()
    close(parameter.grad, matrix, atol=0, rtol=0)
    return optimizer.last_diagnostics["matrix"]


def check_geometry():
    # Full row rank, orthonormal rows, nonzero and unequal column norms.
    matrix = torch.tensor([
        [math.sqrt(0.9), math.sqrt(0.1), 0, 0],
        [0, 0, math.sqrt(0.6), math.sqrt(0.4)],
    ], dtype=DTYPE)
    close(matrix @ matrix.T, torch.eye(2, dtype=DTYPE))
    differences = {}
    for variant in ("normuon", "post"):
        baseline = one_step(matrix, variant, row_mode="neither")
        row = one_step(matrix, variant, "row")
        column = one_step(matrix, variant, "column")
        close(row["D"], baseline["D"])
        close(column["D"].norm(), baseline["D"].norm())
        difference = float((column["D"] - baseline["D"]).norm())
        assert difference > 0.05, difference
        close(column["D"].norm(dim=0), column["D"].norm(dim=0).mean().expand(4))
        assert row["v"].shape == (2, 1)
        assert column["v"].shape == (1, 4)
        differences[variant] = difference
    return {"column_direction_changes": differences}


def check_uniform_columns():
    matrix = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1]], dtype=DTYPE) / 2
    close(matrix @ matrix.T, torch.eye(2, dtype=DTYPE))
    for variant in ("normuon", "post"):
        baseline = one_step(matrix, variant, row_mode="neither")
        for axis in ("row", "column"):
            close(one_step(matrix, variant, axis)["D"], baseline["D"])


def check_zero_and_zero_columns():
    for matrix in (torch.zeros(2, 4, dtype=DTYPE),
                   torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=DTYPE)):
        for variant in ("normuon", "post"):
            for axis in ("row", "column"):
                values = one_step(matrix, variant, axis)
                for key in ("O", "R", "D", "v"):
                    assert torch.isfinite(values[key]).all(), (variant, axis, key)
                if torch.count_nonzero(matrix) == 0:
                    close(values["D"], matrix, atol=0, rtol=0)
                else:
                    close(values["D"][:, 2:], torch.zeros(2, 2, dtype=DTYPE), atol=0, rtol=0)


def check_multistep_ema():
    generator = torch.Generator().manual_seed(7281)
    gradients = [torch.randn(3, 2, 2, 2, generator=generator, dtype=DTYPE) for _ in range(5)]
    for variant in ("normuon", "post"):
        for axis in ("row", "column"):
            parameter = torch.nn.Parameter(torch.zeros_like(gradients[0]))
            optimizer = MatrixOptimizer(
                [("conv", parameter)], variant=variant, normalization_axis=axis,
                method="svd", beta1=0.6, beta2=0.8, lr=0.03,
                weight_decay=0.02, eps_row=1e-12, capture=True,
            )
            momentum = torch.zeros(3, 8, dtype=DTYPE)
            expected_v = torch.zeros((3, 1) if axis == "row" else (1, 8), dtype=DTYPE)
            expected_weight = torch.zeros_like(parameter)
            reduction_dim = 1 if axis == "row" else 0
            for step, gradient in enumerate(gradients, 1):
                flat_gradient = gradient.reshape(3, 8)
                momentum = 0.6 * momentum + 0.4 * flat_gradient
                polar_input = 0.4 * flat_gradient + 0.6 * momentum if variant == "normuon" else momentum
                left, _, right = torch.linalg.svd(polar_input, full_matrices=False)
                orthogonal = left @ right
                expected_v = 0.8 * expected_v + 0.2 * orthogonal.square().mean(dim=reduction_dim, keepdim=True)
                adapted = orthogonal / (expected_v.sqrt() + 1e-12)
                if variant == "post":
                    direction = 0.2 * math.sqrt(adapted.numel()) * adapted / adapted.norm()
                else:
                    direction = adapted * orthogonal.norm() / (adapted.norm() + 1e-12)
                expected_weight = (1 - 0.03 * 0.02) * expected_weight - 0.03 * direction.reshape_as(parameter)
                parameter.grad = gradient.clone()
                optimizer.step()
                values = optimizer.last_diagnostics["conv"]
                close(values["M"], momentum)
                close(values["v"], expected_v)
                close(values["R"], adapted)
                close(values["D"], direction)
                close(parameter, expected_weight)
                close(parameter.grad, gradient, atol=0, rtol=0)
                assert optimizer.state[parameter]["step"] == step


def check_default_and_checkpoint_compatibility():
    generator = torch.Generator().manual_seed(912)
    gradients = [torch.randn(3, 2, 2, 2, generator=generator) for _ in range(3)]
    for variant in ("muon", "normuon", "muon_rms", "post", "pre_momentum", "front_gradient", "airbench"):
        initial = torch.randn(3, 2, 2, 2, generator=generator)
        default_parameter = torch.nn.Parameter(initial.clone())
        explicit_parameter = torch.nn.Parameter(initial.clone())
        default = MatrixOptimizer([("conv", default_parameter)], variant=variant)
        explicit = MatrixOptimizer([("conv", explicit_parameter)], variant=variant, normalization_axis="row")
        for gradient in gradients[:2]:
            default_parameter.grad = gradient.clone()
            explicit_parameter.grad = gradient.clone()
            default.step()
            explicit.step()
            close(default_parameter, explicit_parameter, atol=0, rtol=0)
            for key, value in default.state[default_parameter].items():
                other = explicit.state[explicit_parameter][key]
                if torch.is_tensor(value):
                    close(value, other, atol=0, rtol=0)
                else:
                    assert value == other
        # Old checkpoints do not contain normalization_axis in their groups.
        old_state = copy.deepcopy(default.state_dict())
        for group in old_state["param_groups"]:
            group.pop("normalization_axis")
        restored_parameter = torch.nn.Parameter(default_parameter.detach().clone())
        restored = MatrixOptimizer([("conv", restored_parameter)], variant=variant)
        restored.load_state_dict(old_state)
        default_parameter.grad = gradients[2].clone()
        restored_parameter.grad = gradients[2].clone()
        default.step()
        restored.step()
        close(default_parameter, restored_parameter, atol=0, rtol=0)
    x = gradients[0].reshape(3, 8).double()
    v = torch.zeros(3, 1, dtype=DTYPE)
    expected_v = torch.lerp(v, x.square().mean(dim=1, keepdim=True), 0.05)
    close(row_adapt(x, v, beta2=0.95), x / (expected_v.sqrt() + 1e-8))
    close(v, expected_v)


def check_shape_gating_and_validation():
    for shape in ((2, 4), (4, 2), (3, 3)):
        matrix = torch.arange(1, math.prod(shape) + 1, dtype=DTYPE).reshape(shape)
        for mode in ("neither", "tall", "wide", "both"):
            values = one_step(matrix, "post", "column", mode)
            enabled = mode == "both" or (mode == "tall" and shape[0] > shape[1]) or (mode == "wide" and shape[0] <= shape[1])
            assert (values["v"] is not None) == enabled, (shape, mode)
            if enabled:
                assert values["v"].shape == (1, shape[1])
    parameter = torch.nn.Parameter(torch.zeros(2, 4))
    for axis in ("columns", "", None):
        try:
            MatrixOptimizer([parameter], normalization_axis=axis)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid normalization_axis: %r" % axis)
    for variant in ("pre_momentum", "front_gradient"):
        try:
            MatrixOptimizer([parameter], variant=variant, normalization_axis="column")
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted column adaptation before polar")


def main():
    torch.set_num_threads(1)
    checks = (check_geometry, check_uniform_columns, check_zero_and_zero_columns,
              check_multistep_ema, check_default_and_checkpoint_compatibility,
              check_shape_gating_and_validation)
    results = {}
    for check in checks:
        detail = check()
        results[check.__name__] = {"passed": True, "detail": detail}
    print(json.dumps({"passed": True, "torch": torch.__version__,
                      "device": "cpu", "checks": results}, indent=2))


if __name__ == "__main__":
    main()
