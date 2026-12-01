"""Run resumable presentation experiments for the tunneling project.

Each completed solver/case pair is immediately written to ``results.csv``.
This makes long Q# runs safe to interrupt: rerun the same command with
``--resume`` to calculate only the missing cases.
"""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tunneling.analysis import scattering_coefficients
from tunneling.history import save_history
from tunneling.model import load_parameters
from tunneling.reference import simulate as simulate_python


ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "campaign", "case", "solver", "n_qubits", "N", "dx", "p0", "mean_energy",
    "barrier_height", "barrier_width", "second_barrier_center", "dt", "steps", "time",
    "status", "T", "R", "inside", "t_start", "t_end", "norm_error", "seconds", "reason",
    "max_probability_distance", "max_infidelity", "abs_delta_T", "abs_delta_R",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("convergence", "energy", "resonance"))
    parser.add_argument("--solver", choices=("python", "qsharp", "both"), default="python")
    parser.add_argument("--qubits", type=int, nargs="+", help="Override the qubit counts")
    parser.add_argument("--momenta", type=float, nargs="+", help="Override the incident momenta")
    parser.add_argument("--steps", type=int, help="Override the number of time steps (smoke runs)")
    parser.add_argument("--output", type=Path, help="Destination directory under results/")
    parser.add_argument("--resume", action="store_true", help="Skip completed solver/case pairs")
    parser.add_argument("--save-histories", action="store_true", help="Save full NPZ histories for each run")
    return parser.parse_args()


def campaign_cases(args):
    def with_step_override(p):
        return p if args.steps is None else replace(p, steps=args.steps)

    if args.campaign == "resonance":
        base = replace(load_parameters(ROOT / "config/double_barrier.toml"), steps=680)
        qubits = args.qubits or [base.n_qubits]
        momenta = args.momenta or np.round(np.arange(1.10, 1.801, 0.01), 2)
        return [(f"p{momentum:.2f}-n{bits}", with_step_override(replace(base, n_qubits=bits, p0=momentum)))
                for bits in qubits for momentum in momenta]

    base = load_parameters(ROOT / "config/scattering.toml")
    if args.campaign == "convergence":
        qubits = args.qubits or list(range(7, 13))
        return [(f"n{bits}", with_step_override(replace(base, n_qubits=bits))) for bits in qubits]

    momenta = args.momenta or np.round(np.arange(0.60, 2.201, 0.10), 2)
    qubits = args.qubits or [base.n_qubits]
    return [(f"p{momentum:.2f}-n{bits}", with_step_override(replace(base, n_qubits=bits, p0=momentum)))
            for bits in qubits for momentum in momenta]


def load_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def base_row(campaign, case, solver, p):
    return {
        "campaign": campaign, "case": case, "solver": solver,
        "n_qubits": p.n_qubits, "N": p.size, "dx": p.dx, "p0": p.p0,
        "mean_energy": p.mean_kinetic_energy, "barrier_height": p.barrier_height,
        "barrier_width": p.barrier_width, "second_barrier_center": p.second_barrier_center,
        "dt": p.dt, "steps": p.steps, "time": p.steps * p.dt,
        "max_probability_distance": None, "max_infidelity": None,
        "abs_delta_T": None, "abs_delta_R": None,
    }


def run_solver(campaign, case, solver, p, save_histories, output):
    row = base_row(campaign, case, solver, p)
    try:
        start = perf_counter()
        if solver == "python":
            states = simulate_python(p)
        else:
            from tunneling.quantum import simulate as simulate_qsharp
            quantum_parameters = replace(p, second_barrier_center=None)
            states = simulate_qsharp(quantum_parameters, range(p.steps + 1), ROOT,
                                     second_barrier_center=p.second_barrier_center)
        row["seconds"] = perf_counter() - start
        measurement = scattering_coefficients(states, p)
        row.update(measurement)
        row["norm_error"] = float(np.max(np.abs(np.sum(abs(states) ** 2, axis=1) - 1)))
        if save_histories:
            save_history(output / f"{case}-{solver}.npz", states, p)
        return row, states
    except Exception as error:  # Keep a long campaign progressing after one bad case.
        row.update(status="error", reason=f"{type(error).__name__}: {error}")
        return row, None


def attach_comparison(rows, states_by_solver):
    by_solver = {row["solver"]: row for row in rows}
    if set(by_solver) == {"python", "qsharp"} and all(
            row.get("status") == "estimated" for row in by_solver.values()):
        values = {
            "abs_delta_T": abs(float(by_solver["python"]["T"]) - float(by_solver["qsharp"]["T"])),
            "abs_delta_R": abs(float(by_solver["python"]["R"]) - float(by_solver["qsharp"]["R"])),
        }
        for row in rows:
            row.update(values)
    if set(states_by_solver) != {"python", "qsharp"}:
        return
    python, qsharp = states_by_solver["python"], states_by_solver["qsharp"]
    if python is None or qsharp is None:
        return
    probability_distance = np.abs(abs(python) ** 2 - abs(qsharp) ** 2).sum(axis=1) / 2
    overlap = np.einsum("ij,ij->i", python.conj(), qsharp)
    infidelity = np.clip(1 - abs(overlap) ** 2, 0, 1)
    values = {
        "max_probability_distance": float(probability_distance.max()),
        "max_infidelity": float(infidelity.max()),
    }
    for row in rows:
        row.update(values)


def number(row, field):
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return np.nan


def plot_rows(rows, campaign, output):
    valid = [row for row in rows if row.get("status") == "estimated"]
    if not valid:
        return
    x_field = "N" if campaign == "convergence" else "p0"
    x_label = "Размер сетки N" if campaign == "convergence" else "Импульс p₀"
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    try:
        for solver, color in (("python", "#18548a"), ("qsharp", "#702963")):
            group = sorted((row for row in valid if row["solver"] == solver), key=lambda row: number(row, x_field))
            if group:
                ax.plot([number(row, x_field) for row in group], [number(row, "T") for row in group],
                        "o-", color=color, label=solver)
        ax.set(xlabel=x_label, ylabel="Коэффициент прохождения T", ylim=(-0.03, 1.03))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.savefig(output / "transmission.png", dpi=180)
    finally:
        plt.close(fig)

    if campaign != "convergence":
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    try:
        for solver, color in (("python", "#18548a"), ("qsharp", "#702963")):
            group = sorted((row for row in rows if row["solver"] == solver), key=lambda row: number(row, "N"))
            if group:
                ax.plot([number(row, "N") for row in group], [number(row, "seconds") for row in group],
                        "o-", color=color, label=solver)
        ax.set(xlabel="Размер сетки N", ylabel="Время расчёта, с")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output / "runtime.png", dpi=180)
    finally:
        plt.close(fig)


def main():
    args = parse_args()
    output = args.output or ROOT / "results" / "presentation" / args.campaign
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "results.csv"
    rows = load_rows(csv_path)
    if rows and not args.resume:
        raise SystemExit(f"{csv_path} already exists; use --resume or choose --output")
    completed = {(row["case"], row["solver"]) for row in rows if row.get("status") != "error"}
    solvers = [args.solver] if args.solver != "both" else ["python", "qsharp"]

    (output / "campaign.json").write_text(json.dumps({
        "arguments": vars(args), "output": str(output),
        "cases": [{"case": case, "parameters": asdict(p)} for case, p in campaign_cases(args)],
    }, indent=2, default=str) + "\n", encoding="utf-8")

    for case, p in campaign_cases(args):
        case_rows = [row for row in rows if row.get("case") == case and row.get("solver") in solvers]
        states_by_solver = {}
        if args.save_histories:
            for solver in solvers:
                history_path = output / f"{case}-{solver}.npz"
                if history_path.is_file():
                    with np.load(history_path, allow_pickle=False) as data:
                        states_by_solver[solver] = data["states"]
        for solver in solvers:
            if (case, solver) in completed:
                print(f"skip {case} {solver}", flush=True)
                continue
            row, states = run_solver(args.campaign, case, solver, p, args.save_histories, output)
            case_rows.append(row)
            states_by_solver[solver] = states
            rows.append(row)
            write_rows(csv_path, rows)
            print(f"{case} {solver}: {row['status']} in {row.get('seconds', 0):.2f} s", flush=True)
        attach_comparison(case_rows, states_by_solver)
        if case_rows:
            write_rows(csv_path, rows)

    plot_rows(rows, args.campaign, output)
    successful = sum(row.get("status") == "estimated" for row in rows)
    print(f"{successful}/{len(rows)} estimated results: {output}")


if __name__ == "__main__":
    main()
