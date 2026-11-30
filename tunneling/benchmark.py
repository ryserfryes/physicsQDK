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


def summarize(work, p, seconds):
    comparison = compare_histories(work / "python.npz", work / "qsharp.npz", 30.0,
                                   figure=work / "comparison.png")
    with np.load(work / "qsharp.npz", allow_pickle=False) as data:
        comparison["max_qsharp_fft_state_error"] = spectral_state_error(data["states"], p)
    comparison["seconds"] = seconds
    comparison["median_seconds"] = {name: median(samples) for name, samples in seconds.items()}
    comparison["environment"] = {"platform": platform.platform(), "python": platform.python_version(),
                                 "numpy": np.__version__, "qdk": version("qdk")}
    (work / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return comparison


def benchmark(qsharp_project, output):
    p = load_parameters(ROOT / "config/scattering.toml")
    spec = spec_from_file_location("tunneling.qsharp_candidate", qsharp_project / "tunneling/quantum.py")
    bridge = module_from_spec(spec)
    spec.loader.exec_module(bridge)

    def quantum(params):
        return bridge.simulate(params, range(params.steps + 1), qsharp_project)

    solvers = {"python": simulate_python, "qsharp": quantum}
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
        comparison = summarize(work, p, seconds)
        for path in work.iterdir():
            path.replace(output / path.name)
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Compare both solvers for config/scattering.toml at t=30")
    parser.add_argument("qsharp_project", type=Path, help="Checkout of the qsharp branch")
    args = parser.parse_args()
    result = benchmark(args.qsharp_project.resolve(), ROOT / "results/comparison")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
