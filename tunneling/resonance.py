import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import scattering_coefficients
from .benchmark import load_qsharp_solver
from .model import load_parameters
from .reference import simulate


ROOT = Path(__file__).resolve().parents[1]
QSHARP_MOMENTA = (1.20, 1.39, 1.65)


def measure(solver, p):
    states = solver(p)
    result = scattering_coefficients(states, p, at_step=p.steps)
    return {"N": p.size, "dx": p.dx, "p0": p.p0, "mean_energy": p.mean_kinetic_energy,
            "time": p.steps * p.dt, **result}


def plot(rows, base, path):
    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    try:
        for size, style in ((base.size, "--"), (2 * base.size, "-")):
            group = [r for r in rows if r["solver"] == "Python" and r["N"] == size]
            ax.plot([r["mean_energy"] for r in group], [r.get("T", np.nan) for r in group],
                    style, label=f"Python, N = {size}")
        points = [r for r in rows if r["solver"] == "Q#" and r["status"] == "estimated"]
        ax.scatter([r["mean_energy"] for r in points], [r["T"] for r in points],
                   marker="D", s=48, facecolor="white", edgecolor="#702963", zorder=3,
                   label=f"Q#, N = {base.size}")
        ax.axvline(base.barrier_height, color="0.55", lw=1, ls=":", label="Высота барьера")
        ax.set(xlabel="Средняя кинетическая энергия пакета", ylabel="Коэффициент прохождения T",
               title="Прохождение гауссова пакета через два барьера")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Measure the double-barrier transmission peak")
    parser.add_argument("qsharp_project", type=Path, help="Checkout of the qsharp branch")
    parser.add_argument("--output", type=Path, default=ROOT / "results/resonance")
    args = parser.parse_args()
    base = replace(load_parameters(ROOT / "config/double_barrier.toml"), steps=680)
    quantum = load_qsharp_solver(args.qsharp_project.resolve())
    rows = []
    for p0 in QSHARP_MOMENTA:
        rows.append({"solver": "Q#", **measure(quantum, replace(base, p0=p0))})
        print(f"Q# p0={p0:.2f}: {rows[-1]['status']}", flush=True)
    for bits in (base.n_qubits, base.n_qubits + 1):
        for hundredths in range(110, 181):
            p = replace(base, n_qubits=bits, p0=hundredths / 100)
            rows.append({"solver": "Python", **measure(simulate, p)})
        print(f"Python N={2 ** bits}: scan complete", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "transmission.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("solver", "N", "dx", "p0", "mean_energy", "time",
                  "status", "T", "R", "inside", "t_start", "t_end", "reason")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, base, args.output / "transmission.png")
    valid = sum(r["status"] == "estimated" for r in rows)
    print(f"{valid}/{len(rows)} estimates. Results: {args.output}")


if __name__ == "__main__":
    main()
