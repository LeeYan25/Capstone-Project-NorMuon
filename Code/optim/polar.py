"""Polar approximations, without implicit BF16 conversion or compilation.

The Jordan iteration is adapted from the retained official ../muon.py and
../normuon.py. All methods receive the same Frobenius-normalized input. SVD
returns the support polar factor: zero singular directions are not completed.
"""

import torch


JORDAN = (3.4445, -4.7750, 2.0315)
CUBIC = (1.5, -0.5, 0.0)
QUINTIC = (15.0 / 8, -10.0 / 8, 3.0 / 8)


def _matrix(x):
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("Expected one floating-point matrix [rows, columns].")
    # The main protocol uses FP32, the controlled experiments use FP64.
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def svd_polar(x, return_info=False):
    """Support polar factor with a rank threshold at the input precision.

    Pass ``x.double()`` for the FP64 diagnostic reference; FP32 training uses
    the FP32 threshold. The input and training state are never modified.
    """
    x = _matrix(x)
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    sigma_max = s.max() if s.numel() else x.new_tensor(0.0)
    threshold = max(x.shape) * torch.finfo(x.dtype).eps * sigma_max
    keep = s > threshold
    q = (u * keep.to(x.dtype).unsqueeze(0)) @ vh
    if not return_info:
        return q
    info = {
        "rank": int(keep.sum().item()),
        "rank_fp32": int((s > max(x.shape) * torch.finfo(torch.float32).eps * sigma_max).sum().item()),
        "threshold": float(threshold.item()),
        "singular_values": s,
    }
    return q, info


def polar(x, method="jordan", steps=5, coefficients=None, eps_norm=1e-7):
    """Apply a fixed number of cubic/quintic iterations or support SVD.

    ``jordan`` is the official Muon polynomial. ``quintic`` is the standard
    convergent fifth-degree polynomial, an optional comparison. ``custom``
    requires a frozen (a, b, c) tuple for a*x + b*x^3 + c*x^5.
    """
    x = _matrix(x)
    if method == "svd":
        return svd_polar(x)
    if int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if eps_norm <= 0:
        raise ValueError("eps_norm must be positive")
    defaults = {"jordan": JORDAN, "cubic": CUBIC, "quintic": QUINTIC}
    if method == "custom":
        if coefficients is None or len(coefficients) != 3:
            raise ValueError("custom requires exactly three frozen coefficients")
        a, b, c = map(float, coefficients)
    elif method in defaults:
        if coefficients is not None:
            raise ValueError("Use method='custom' when passing coefficients")
        a, b, c = defaults[method]
    else:
        raise ValueError("Unknown polar method: %s" % method)

    transpose = x.shape[0] > x.shape[1]
    y = x.t() if transpose else x
    y = y / (torch.linalg.vector_norm(y) + eps_norm)
    for _ in range(int(steps)):
        gram = y @ y.t()
        if c == 0:
            # Cubic has one fewer matrix product per iteration.
            y = a * y + b * (gram @ y)
        else:
            # Keep the official implementation's multiplication order.
            polynomial = b * gram + (c * gram) @ gram
            y = a * y + polynomial @ y
    return y.t() if transpose else y


@torch.no_grad()
def calibrate_cubic(matrices, candidates=(3, 5, 10, 15, 20, 30, 40, 50, 60),
                    tolerance=1e-3, eps_norm=1e-7):
    """Select one K for a frozen calibration collection, never during training.

    Every nonzero matrix must meet the spectral-error tolerance. On failure
    return the largest tested K with calibrated=False, retaining all errors.
    """
    candidates = sorted(set(int(k) for k in candidates))
    if not candidates or candidates[0] < 0 or tolerance <= 0:
        raise ValueError("Provide nonnegative candidate steps and a positive tolerance")
    records = []
    nonzero_count = 0
    passed = {k: True for k in candidates}
    failures = {k: 0 for k in candidates}
    for index, x in enumerate(matrices):
        reference, info = svd_polar(x.double(), return_info=True)
        nonzero_count += int(info["rank"] > 0)
        for k in candidates:
            output = polar(x, method="cubic", steps=k, eps_norm=eps_norm)
            error = float(torch.linalg.matrix_norm(output.double() - reference, ord=2).item())
            success = error <= tolerance
            if info["rank"] > 0:
                passed[k] = passed[k] and success
                failures[k] += int(not success)
            records.append({"matrix_index": index, "steps": k, "rank": info["rank"],
                            "error_spectral": error, "passed": success})
    chosen = next((k for k in candidates if passed[k] and nonzero_count), candidates[-1])
    return {"steps": chosen, "calibrated": bool(nonzero_count and passed[chosen]),
            "tolerance": tolerance, "nonzero_matrices": nonzero_count,
            "failures": failures[chosen], "records": records}
