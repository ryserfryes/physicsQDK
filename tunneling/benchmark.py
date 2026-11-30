import argparse
from dataclasses import replace
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .compare import compare_histories
from .history import save_history
from .model import initial_amplitudes, load_parameters, potential
from .reference import simulate as simulate_python


ROOT = Path(__file__).resolve().parents[1]


def spectral_state_error(states, p):
    state = initial_amplitudes(p)
    k = 2 * np.pi * np.fft.fftfreq(p.size, p.dx)
    kinetic = np.exp(-0.5j * p.dt * p.hbar * k ** 2 / p.mass)
    half_barrier = np.exp(-0.5j * p.dt * potential(p) / p.hbar)
    maximum = 0.0
    for step, candidate in enumerate(states):
        if step:
            state = half_barrier * np.fft.ifft(kinetic * np.fft.fft(half_barrier * state))
        overlap = np.vdot(state, candidate)
        phase = overlap.conjugate() / abs(overlap) if overlap else 1
        maximum = max(maximum, float(np.linalg.norm(state - phase * candidate)))
    return maximum


def summarize(work, p, seconds, measurement_time=30.0):
    comparison = compare_histories(work / "python.npz", work / "qsharp.npz", measurement_time,
                                   figure=work / "comparison.png")
    with np.load(work / "qsharp.npz", allow_pickle=False) as data:
        comparison["max_qsharp_fft_state_error"] = spectral_state_error(data["states"], p)
    comparison["seconds"] = seconds
    comparison["median_seconds"] = {name: median(samples) for name, samples in seconds.items()}
    comparison["environment"] = {"platform": platform.platform(), "python": platform.python_version(),
                                 "numpy": np.__version__, "qdk": version("qdk")}
    (work / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return comparison


def load_qsharp_solver(qsharp_project):
    spec = spec_from_file_location("tunneling.qsharp_candidate", qsharp_project / "tunneling/quantum.py")
    bridge = module_from_spec(spec)
    spec.loader.exec_module(bridge)

    def quantum(params):
        steps = range(params.steps + 1)
        if params.second_barrier_center is None:
            return bridge.simulate(params, steps, qsharp_project)
        return bridge.simulate(replace(params, second_barrier_center=None), steps, qsharp_project,
                               second_barrier_center=params.second_barrier_center)

    return quantum


def benchmark(qsharp_project, output, config=ROOT / "config/scattering.toml", measurement_time=30.0):
    p = load_parameters(config)
    if not 0 <= measurement_time <= p.steps * p.dt or not np.isclose(
            round(measurement_time / p.dt) * p.dt, measurement_time, atol=1e-12, rtol=0):
        raise ValueError("Measurement time must be on a saved step")
    if p.second_barrier_center is not None:
        output = output / "double_barrier"
    solvers = {"python": simulate_python, "qsharp": load_qsharp_solver(qsharp_project)}
    for solve in solvers.values():
        solve(replace(p, steps=1))
    seconds = {name: [] for name in solvers}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        for repeat in range(3):
            names = list(solvers) if repeat % 2 == 0 else list(reversed(solvers))
            for name in names:
                start = perf_counter()
                states = solvers[name](p)
                elapsed = perf_counter() - start
                seconds[name].append(elapsed)
                print(f"{name} {repeat + 1}/3: {elapsed:.3f} s", flush=True)
                if repeat == 0:
                    save_history(work / f"{name}.npz", states, p)
                del states
        comparison = summarize(work, p, seconds, measurement_time)
        for path in work.iterdir():
            path.replace(output / path.name)
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Compare the Python and QDK solvers")
    parser.add_argument("qsharp_project", type=Path, help="Checkout of the qsharp branch")
    parser.add_argument("--config", type=Path, default=ROOT / "config/scattering.toml")
    parser.add_argument("--time", type=float, default=30.0)
    args = parser.parse_args()
    result = benchmark(args.qsharp_project.resolve(), ROOT / "results/comparison", args.config, args.time)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
