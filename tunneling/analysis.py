"""Shared diagnostics; inside-barrier probability is reported separately."""
import numpy as np
from .model import Parameters, make_grid


def _region_sums(probability, first, stop):
    return (
        probability[..., :first].sum(axis=-1),
        probability[..., first:stop].sum(axis=-1),
        probability[..., stop:].sum(axis=-1),
    )


def region_probabilities(alpha: np.ndarray, p: Parameters) -> dict[str, float]:
    alpha = np.asarray(alpha)
    if alpha.shape != (p.size,) or not np.all(np.isfinite(alpha)):
        raise ValueError("Expected a finite amplitude vector matching the grid")
    probability = np.abs(alpha) ** 2
    first, stop = make_grid(p).searchsorted(p.scattering_bounds)
    left, inside, right = _region_sums(probability, first, stop)
    return {
        "left": float(left),
        "inside": float(inside),
        "right": float(right),
        "norm": float(probability.sum()),
    }


def _momentum_probability(state, modes):
    spectrum = np.fft.fft(state, norm="ortho")
    return np.sum(np.abs(spectrum[modes]) ** 2)


def scattering_coefficients(states: np.ndarray, p: Parameters, *, at_step: int | None = None) -> dict:
    states = np.asarray(states)
    if states.shape != (p.steps + 1, p.size):
        raise ValueError("Expected the complete state history on the spatial grid")
    if at_step is not None and (not isinstance(at_step, (int, np.integer))
                                or isinstance(at_step, bool) or not 0 <= at_step <= p.steps):
        raise ValueError("Measurement step is outside the simulation")
    x = make_grid(p)
    left_edge, right_edge = p.scattering_bounds
    first, stop = x.searchsorted([left_edge, right_edge])
    probability = np.abs(states) ** 2
    left, inside, right = _region_sums(probability, first, stop)
    if not np.allclose(left + inside + right, 1, atol=1e-8, rtol=0):
        raise ValueError("Expected finite, normalized states")

    region_tolerance = 1e-3
    momentum_tolerance = 5e-3
    frequencies = np.fft.fftfreq(p.size)
    right_moving = frequencies > 0
    left_moving = (frequencies < 0) & (frequencies > -0.5)
    if (p.p0 <= 0 or inside[0] + right[0] > region_tolerance or
            _momentum_probability(states[0], ~right_moving) > momentum_tolerance):
        return {"status": "unavailable", "reason": "Expected a packet incident from the left with positive momentum"}

    edge_width = max(p.dx, p.sigma_x)
    edge = (x < p.x_min + edge_width) | (x >= p.x_max - edge_width)
    edge_hits = np.flatnonzero(probability[:, edge].sum(axis=1) > 1e-4)
    limit = int(edge_hits[0]) if edge_hits.size else len(states)
    times = np.arange(len(states)) * p.dt
    crossing_time = p.sigma_x / p.p0 * p.mass
    window_steps = max(2, int(times.searchsorted(crossing_time)))
    left_mask, right_mask = x < left_edge, x >= right_edge
    begin = 0 if at_step is None else max(0, at_step - window_steps)
    clear_since = begin
    for end in range(begin, limit if at_step is None else min(limit, at_step + 1)):
        if inside[end] > region_tolerance:
            clear_since = end + 1
            continue
        state = states[end]
        incoming = (_momentum_probability(state * left_mask, ~left_moving)
                    + _momentum_probability(state * right_mask, ~right_moving))
        if incoming > momentum_tolerance:
            clear_since = end + 1
            continue
        start = end - window_steps
        if start < clear_since or (at_step is not None and end != at_step):
            continue
        window = slice(start, end + 1)
        if max(np.ptp(left[window]), np.ptp(right[window])) <= region_tolerance:
            return {
                "status": "estimated",
                "T": float(right[end]), "R": float(left[end]), "inside": float(inside[end]),
                "t_start": float(times[start]), "t_end": float(times[end]),
            }

    if edge_hits.size and (at_step is None or at_step >= limit):
        reason = "Probability near a periodic boundary exceeded the limit before separation. Enlarge the domain."
    elif at_step is None:
        reason = "No separated, stable interval yet. Extend the simulation."
    else:
        reason = "No separated, stable interval at the requested time."
    return {"status": "unavailable", "reason": reason}
