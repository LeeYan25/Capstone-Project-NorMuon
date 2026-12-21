"""Quintic iteration, extrema and safety constraints from Appendix C."""
import numpy as np


def polynomial(x, coefficients):
    a, b, c = coefficients
    return x * (a + x * x * (b + c * x * x))


def real_roots(coefficients):
    coefficients = np.trim_zeros(np.asarray(coefficients, dtype=float), "f")
    if len(coefficients) < 2:
        return []
    return [float(root.real) for root in np.roots(coefficients) if abs(root.imag) < 1e-10]


def polynomial_interval(coefficients, lower, upper):
    a, b, c = coefficients
    points = [lower, upper]
    for z in real_roots([5 * c, 3 * b, a]):
        if z >= 0:
            root = np.sqrt(z)
            points.extend(x for x in (root, -root) if lower <= x <= upper)
    values = polynomial(np.asarray(points), coefficients)
    return float(values.min()), float(values.max())


def interval_error(coefficients, steps=5, lower=1e-3):
    interval = (lower, 1.0)
    history = [interval]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            if not np.isfinite(interval).all() or max(abs(x) for x in interval) > 1e50:
                return float("inf"), history
            interval = polynomial_interval(coefficients, *interval)
            history.append(interval)
    return max(abs(interval[0] - 1), abs(interval[1] - 1)), history


def safety(coefficients, bound=1.25, minimum_ratio=0.1):
    a, b, c = coefficients
    lower, upper = polynomial_interval(coefficients, 0, bound)
    z = [0, bound * bound]
    if c != 0 and 0 <= -b / (2 * c) <= bound * bound:
        z.append(-b / (2 * c))
    ratio = min(a + b * value + c * value * value for value in z)
    violation = max(0, -lower) + max(0, upper - bound) + max(0, minimum_ratio - ratio)
    return violation, {"p_min": lower, "p_max": upper, "ratio_min": ratio}


