import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import scattering_coefficients
from .history import save_history
from .model import load_parameters
from .reference import simulate
from .theory import packet_transmission


ROOT = Path(__file__).resolve().parents[1]
SWEEPS = (("energy", "mean_energy", "Средняя кинетическая энергия"),
          ("height", "barrier_height", "Высота барьера"),
          ("width", "barrier_width", "Ширина барьера"))


def study_cases(base):
    for bits in (base.n_qubits - 1, base.n_qubits, base.n_qubits + 1):
        yield "grid", replace(base, n_qubits=bits)
    for steps in (base.steps // 2, base.steps, base.steps * 2):
        yield "time", replace(base, steps=steps, dt=base.steps * base.dt / steps)
    for i in range(3):
        yield "domain", replace(base, n_qubits=base.n_qubits + i,
                                x_min=base.x_min * 2 ** i, x_max=base.x_max * 2 ** i)
    for momentum in (1.0, 1.15, 1.4, 1.7, 2.0):
        yield "energy", replace(base, p0=momentum)
    for height in (0.0, 0.5, 1.0, 1.5, 2.0):
        yield "height", replace(base, barrier_height=height)
    for width in (0.5, 1.0, 1.5, 2.0, 2.5):
        yield "width", replace(base, barrier_width=width)


def measure(p, fixed_time, reference_path=None):
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        states = simulate(p)
        elapsed.append(perf_counter() - start)
        if len(elapsed) < 3:
            del states
    if reference_path is not None:
        save_history(reference_path, states, p)
    measurements = {"plateau": scattering_coefficients(states, p)}
    if fixed_time is not None:
        step = round(fixed_time / p.dt)
        if not np.isclose(step * p.dt, fixed_time, atol=1e-12, rtol=0):
            raise ValueError("The common measurement time must fall on a saved step")
        measurements["fixed"] = scattering_coefficients(states, p, at_step=step)
    theory = packet_transmission(p)
    common = {**asdict(p), "N": p.size, "dx": p.dx,
              "mean_energy": (p.p0 ** 2 + (p.hbar / (2 * p.sigma_x)) ** 2) / (2 * p.mass),
              "T_theory": theory, "R_theory": 1 - theory,
              "seconds_1": elapsed[0], "seconds_2": elapsed[1], "seconds_3": elapsed[2],
              "seconds_median": median(elapsed)}
    return {key: {**common, "T": None, "R": None, "inside": None, "t_start": None, "t_end": None,
                  "reason": "", **result} for key, result in measurements.items()}


def plot_sweeps(rows, destination):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    try:
        for ax, (series, column, label) in zip(axes, SWEEPS):
            group = [row for row in rows if row["series"] == series]
            values = [row[column] for row in group]
            ax.plot(values, [row["T_theory"] for row in group], color="#d17125", label="Теория для пакета")
            ax.plot(values, [row["T"] for row in group], "o", mfc="white", color="#18548a", label="Python")
            ax.set(xlabel=label, ylim=(-0.03, 1.03))
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Коэффициент прохождения T")
        axes[0].legend()
        fig.savefig(destination, dpi=180)
    finally:
        plt.close(fig)


def main():
    base = load_parameters(ROOT / "config/scattering.toml")
    output = ROOT / "results/study"
    output.mkdir(parents=True, exist_ok=True)
    simulate(base)
    measured = {}
    rows = []
    for series, p in study_cases(base):
        fixed = series in ("grid", "time", "domain")
        if p not in measured:
            measured[p] = measure(p, 30.0 if fixed else None,
                                  output / "python_reference.npz" if p == base else None)
        rows.append({"series": series, **measured[p]["fixed" if fixed else "plateau"]})
    with (output / "study.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    environment = {"platform": platform.platform(), "machine": platform.machine(),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "timed_call": "simulate(p)", "warmup_runs": 1, "timed_runs_per_case": 3}
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    plot_sweeps(rows, output / "transmission.png")
    valid = sum(row["status"] == "estimated" for row in rows)
    print(f"{valid}/{len(rows)} estimates. Results: {output}")


if __name__ == "__main__":
    main()
