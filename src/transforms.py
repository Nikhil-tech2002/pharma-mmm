"""Marketing-response transforms used before feeding spend into the MMM regression.

Adstock captures the *carryover* effect of media spend (this month's
exposure still nudges behavior next month), and saturation captures
*diminishing returns* (doubling spend does not double response).
"""
import numpy as np


def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Geometric adstock: a_t = x_t + decay * a_{t-1}."""
    out = np.zeros_like(x, dtype=float)
    carry = 0.0
    for t, val in enumerate(x):
        carry = val + decay * carry
        out[t] = carry
    return out


def saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Hill saturation curve, scaled to [0, max(x)] range.

    alpha: shape (higher = steeper S-curve)
    gamma: half-saturation point, as a fraction of x's max value
    """
    x_max = x.max() if x.max() > 0 else 1.0
    half_sat = gamma * x_max
    return x_max * (x**alpha) / (x**alpha + half_sat**alpha + 1e-9)


def apply_channel_transform(x: np.ndarray, decay: float = 0.5, alpha: float = 2.0, gamma: float = 0.5) -> np.ndarray:
    """Adstock, then saturate. This is the standard MMM transform order."""
    return saturation(adstock(x, decay), alpha, gamma)
