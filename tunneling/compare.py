import argparse
from dataclasses import fields
import json

import numpy as np

from .analysis import scattering_coefficients
from .model import Parameters, make_grid


def _read_history(path):
    with np.load(path, allow_pickle=False) as data:
        p = Parameters(**json.loads(data["parameters"].item()))
        times = np.arange(p.steps + 1) * p.dt
        for key, expected in (("times", times), ("x", make_grid(p)), ("dx", p.dx)):
            values = data[key]
            if values.shape != np.shape(expected) or not np.allclose(values, expected, rtol=0, atol=1e-12):
                raise ValueError(f"{path}: {key} disagrees with the saved parameters")
        states = data["states"]
        if states.shape != (len(times), p.size):
            raise ValueError(f"{path}: expected a complete history in coordinate order")
    return p, states


def compare_histories(reference_path, candidate_path, measurement_time, *, figure=None):
    ref, reference = _read_history(reference_path)
    cand, candidate = _read_history(candidate_path)
    for field in fields(ref):
        key = field.name
        if key not in ("steps", "dt", "shots") and getattr(ref, key) != getattr(cand, key):
            raise ValueError(f"Different values of {key}")

    common_dt = max(ref.dt, cand.dt)
    samples = []
    measurements = []
    for p, states in ((ref, reference), (cand, candidate)):
        stride = round(common_dt / p.dt)
        if not np.isclose(stride * p.dt, common_dt, atol=1e-12, rtol=0) or p.steps % stride:
            raise ValueError("Expected aligned snapshot times")
        step = round(measurement_time / p.dt)
        if not np.isclose(step * p.dt, measurement_time, atol=1e-12, rtol=0):
            raise ValueError("Measurement time must be present in both histories")
        measurements.append(scattering_coefficients(states, p, at_step=step))
        samples.append(states[::stride])
    a, b = samples
    if a.shape != b.shape:
        raise ValueError("Expected equal simulation durations")
    tv = np.abs(np.abs(a) ** 2 - np.abs(b) ** 2).sum(axis=1) / 2
    overlap = np.einsum("ij,ij->i", a.conj(), b)
    infidelity = np.clip(1 - abs(overlap) ** 2, 0, 1)
    index = round(measurement_time / common_dt)
    if figure is not None:
        from .plots import plot_solver_comparison
        plot_solver_comparison(ref, measurement_time, a[index], b[index],
                               np.arange(len(a)) * common_dt, tv, figure)
    result = {"snapshots": len(a), "max_probability_distance": float(tv.max()),
              "time_of_max_distance": float(tv.argmax() * common_dt),
              "max_infidelity": float(infidelity.max()), "initial_fidelity": float(1 - infidelity[0]),
              "measurement_time": measurement_time, "probability_distance_at_time": float(tv[index]),
              "infidelity_at_time": float(infidelity[index]),
              "reference": measurements[0], "candidate": measurements[1]}
    if all(m["status"] == "estimated" for m in measurements):
        for key in ("T", "R"):
            result[f"abs_delta_{key}"] = abs(measurements[0][key] - measurements[1][key])
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare two wave-packet NPZ histories")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--time", required=True, type=float)
    args = parser.parse_args()
    print(json.dumps(compare_histories(args.reference, args.candidate, args.time), indent=2))


if __name__ == "__main__":
    main()
