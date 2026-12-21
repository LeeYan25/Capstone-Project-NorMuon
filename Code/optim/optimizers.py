"""Official Muon/NorMuon CNN adapters and explicitly separate ablations.

Sources are preserved in ../muon.py and ../normuon.py. The official formulas
are retained, with these deliberate changes: FP32/FP64 instead of BF16,
single-device execution, skipping missing gradients, and keeping convolution
updates flattened through *all* normalization statistics and norm restoration.
"""

import math

import torch

from .polar import polar


def fixed_rms(x, target=0.2):
    """Normalize the whole update, returning zero for a zero input."""
    norm = torch.linalg.vector_norm(x)
    denominator = torch.where(norm > 0, norm, torch.ones_like(norm))
    return (target * math.sqrt(x.numel()) / denominator) * x


def axis_adapt(x, v, beta2=0.95, eps_row=1e-8, normalization_axis="row"):
    """Update a row/column EMA in-place and return the adapted matrix."""
    if normalization_axis not in {"row", "column"}:
        raise ValueError("normalization_axis must be row or column")
    reduction_dim = 1 if normalization_axis == "row" else 0
    v.lerp_(x.square().mean(dim=reduction_dim, keepdim=True), 1 - beta2)
    return x / (v.sqrt() + eps_row)


def row_adapt(x, v, beta2=0.95, eps_row=1e-8):
    """Backward-compatible row-only adaptation helper."""
    return axis_adapt(x, v, beta2=beta2, eps_row=eps_row)


class MatrixOptimizer(torch.optim.Optimizer):
    """One readable matrix update shared by the training experiments.

    ``named_params`` accepts (name, parameter) pairs or plain parameters.
    Official variants ``muon``/``normuon`` use EMA and Nesterov; mechanism
    variants ``muon_rms``/``post``/``pre_momentum``/``front_gradient`` use EMA
    without Nesterov and fixed RMS. ``airbench`` is the optional source-rule
    reference (sum-gradient restoration, accumulated momentum and projection).

    Set ``capture`` before a step to collect cloned, detached DEVICE tensors
    in ``last_diagnostics``. The caller controls CPU copies and file writes.
    ``capture_z_only`` saves just the actual polar input for full-history replay.
    Neither mode performs SVD or consumes random numbers.
    """

    def __init__(self, named_params, lr=0.02, weight_decay=0.0, variant="normuon",
                 method="jordan", steps=None, coefficients=None, beta1=None,
                 beta2=0.95, scale_mode=None, rms_target=0.2, row_mode="both",
                 eps_norm=1e-7, eps_row=None, batch_size=2000, capture=False,
                 capture_z_only=False, normalization_axis="row"):
        variants = {"muon", "normuon", "muon_rms", "post", "pre_momentum",
                    "front_gradient", "airbench"}
        if variant not in variants:
            raise ValueError("Unknown matrix optimizer variant: %s" % variant)
        if row_mode not in {"neither", "tall", "wide", "both"}:
            raise ValueError("row_mode must be neither, tall, wide or both")
        if normalization_axis not in {"row", "column"}:
            raise ValueError("normalization_axis must be row or column")
        if normalization_axis == "column" and variant in {"pre_momentum", "front_gradient"}:
            raise ValueError("Column normalization is supported only after polar")
        official = variant in {"muon", "normuon"}
        scale_mode = scale_mode or ("official" if official else "rms")
        if scale_mode not in {"official", "rms"}:
            raise ValueError("scale_mode must be official or rms")
        if not official and variant != "airbench" and scale_mode != "rms":
            raise ValueError("Mechanism variants use fixed RMS by definition")
        if variant == "airbench" and weight_decay != 0:
            raise ValueError("The Airbench reference has no hidden weight decay")
        beta1 = (0.6 if variant == "airbench" else 0.95) if beta1 is None else beta1
        steps = (3 if variant == "airbench" else 5) if steps is None else steps
        eps_row = (1e-10 if official else 1e-8) if eps_row is None else eps_row
        if lr < 0 or weight_decay < 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Invalid learning rate, decay or momentum coefficient")
        if eps_row <= 0 or rms_target <= 0 or batch_size <= 0:
            raise ValueError("eps_row, rms_target and batch_size must be positive")

        params, names = [], []
        for index, item in enumerate(named_params):
            if isinstance(item, tuple):
                name, parameter = item
            else:
                name, parameter = "parameter_%d" % index, item
            if parameter.ndim < 2:
                raise ValueError("Only matrix/convolution parameters belong here: %s" % name)
            params.append(parameter)
            names.append(name)
        defaults = dict(lr=lr, weight_decay=weight_decay, variant=variant,
                        method=method, steps=steps, coefficients=coefficients,
                        beta1=beta1, beta2=beta2, scale_mode=scale_mode,
                        rms_target=rms_target, row_mode=row_mode, eps_norm=eps_norm,
                        eps_row=eps_row, batch_size=batch_size,
                        normalization_axis=normalization_axis)
        super().__init__([dict(params=params, param_names=names)], defaults)
        self.capture = capture
        self.capture_z_only = capture_z_only
        self.last_diagnostics = {}

    @staticmethod
    def _row_enabled(shape, mode):
        # Square matrices share the full-row-rank geometry of wide matrices.
        return (mode == "both" or (mode == "tall" and shape[0] > shape[1])
                or (mode == "wide" and shape[0] <= shape[1]))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.last_diagnostics = {}
        for group in self.param_groups:
            for name, parameter in zip(group["param_names"], group["params"]):
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise ValueError("Sparse matrix gradients are unsupported")
                # reshape, unlike view, also accepts channels-last convolution.
                gradient = parameter.grad.reshape(parameter.shape[0], -1)
                state = self.state[parameter]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(gradient)
                    state["step"] = 0
                momentum = state["momentum_buffer"]
                variant, beta1 = group["variant"], group["beta1"]
                # Optimizer checkpoints written before axis support are row-only.
                normalization_axis = group.get("normalization_axis", "row")
                row_enabled = (variant in {"normuon", "post", "pre_momentum", "front_gradient"}
                               and self._row_enabled(gradient.shape, group["row_mode"]))
                if row_enabled and "second_momentum_buffer" not in state:
                    statistics_shape = (gradient[:, :1] if normalization_axis == "row"
                                        else gradient[:1, :])
                    state["second_momentum_buffer"] = torch.zeros_like(statistics_shape)
                v = state.get("second_momentum_buffer")
                raw_row = None

                if variant == "airbench":
                    sum_gradient = group["batch_size"] * gradient
                    momentum.mul_(beta1).add_(sum_gradient)
                    z = sum_gradient + beta1 * momentum
                else:
                    momentum.lerp_(gradient, 1 - beta1)
                    z = (gradient.lerp(momentum, beta1)
                         if variant in {"muon", "normuon"} else momentum)

                if row_enabled and variant in {"pre_momentum", "front_gradient"}:
                    statistics_input = gradient if variant == "front_gradient" else momentum
                    v.lerp_(statistics_input.square().mean(dim=1, keepdim=True), 1 - group["beta2"])
                    raw_row = momentum / (v.sqrt() + group["eps_row"])
                    z = raw_row

                orthogonal = polar(z, method=group["method"], steps=group["steps"],
                                   coefficients=group["coefficients"], eps_norm=group["eps_norm"])
                transformed = orthogonal
                if row_enabled and variant in {"normuon", "post"}:
                    raw_row = axis_adapt(orthogonal, v, group["beta2"], group["eps_row"],
                                         normalization_axis=normalization_axis)
                    transformed = raw_row

                if variant == "airbench":
                    direction = orthogonal
                elif group["scale_mode"] == "rms":
                    direction = fixed_rms(transformed, group["rms_target"])
                else:
                    if row_enabled:
                        transformed = transformed * (torch.linalg.vector_norm(orthogonal)
                                                     / (torch.linalg.vector_norm(transformed) + group["eps_row"]))
                    shape_scale = math.sqrt(max(1, gradient.shape[0] / gradient.shape[1]))
                    direction = shape_scale * transformed

                if self.capture:
                    values = {"W": parameter.reshape(gradient.shape), "G": gradient,
                              "M": momentum, "Z": z, "O": orthogonal, "R": raw_row,
                              "D": direction, "v": v}
                    self.last_diagnostics[name] = {
                        key: value.detach().clone() if value is not None else None
                        for key, value in values.items()
                    }
                elif self.capture_z_only:
                    self.last_diagnostics[name] = {"Z": z.detach().clone()}

                if variant == "airbench":
                    weight_norm = torch.linalg.vector_norm(parameter)
                    if weight_norm.item() == 0:
                        raise ValueError("Airbench weight projection is undefined for a zero weight")
                    parameter.mul_(math.sqrt(gradient.shape[0]) / weight_norm)
                else:
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(direction.reshape(parameter.shape), alpha=-group["lr"])
                state["step"] += 1
        return loss
