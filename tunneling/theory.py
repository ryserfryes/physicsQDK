import numpy as np

from .model import Parameters


def plane_transmission(energy, p: Parameters):
    energy = np.asarray(energy, dtype=float)
    if np.any(energy < 0) or not np.all(np.isfinite(energy)):
        raise ValueError("Expected finite, nonnegative kinetic energy")
    height = p.barrier_height
    if height == 0:
        return np.ones_like(energy)
    if p.second_barrier_center is not None:
        raise ValueError("This transmission formula is for a single rectangular barrier")
    argument = p.barrier_width * np.sqrt(2 * p.mass * abs(energy - height)) / p.hbar
    factor = np.array(np.sinc(argument / np.pi))
    below = energy < height
    with np.errstate(over="ignore"):
        factor[below] = np.sinh(argument[below]) / argument[below]
        penalty = p.mass * (height * p.barrier_width / p.hbar) ** 2 * factor ** 2 / 2
    return energy / (energy + penalty)


def packet_transmission(p: Parameters):
    sigma_p = p.hbar / (2 * p.sigma_x)
    lower = max(-10.0, -p.p0 / sigma_p)
    if lower >= 10:
        return 0.0
    dz = (10 - lower) / 8192
    z = lower + (np.arange(8192) + 0.5) * dz
    energy = (p.p0 + sigma_p * z) ** 2 / (2 * p.mass)
    weights = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    return float(dz * np.sum(weights * plane_transmission(energy, p)))
