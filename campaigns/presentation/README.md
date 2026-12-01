# Presentation campaigns

`run_campaign.py` creates reproducible, resumable calculation series for the
project presentation. Results are deliberately written under `results/`, which
is ignored by Git; the script and these instructions remain versioned.

Every completed case is appended to `results.csv` immediately. A stopped job is
resumed by repeating exactly the same command with `--resume`. The output also
contains the resolved parameters in `campaign.json` and, after completion,
plots of transmission (and runtime for the convergence campaign).

Run commands from the project root with the local environment:

```powershell
.\.venv\Scripts\python.exe campaigns\presentation\run_campaign.py convergence --solver python --output results\presentation\convergence-python
.\.venv\Scripts\python.exe campaigns\presentation\run_campaign.py energy --solver python --output results\presentation\energy-python
.\.venv\Scripts\python.exe campaigns\presentation\run_campaign.py resonance --solver python --output results\presentation\resonance-python
```

The defaults are suitable for the final presentation:

| Campaign | Default cases | Purpose |
| --- | --- | --- |
| `convergence` | 7 through 12 qubits | Resolution, norm preservation, T/R stability, runtime |
| `energy` | `p0 = 0.60...2.20`, step 0.10 | Energy dependence for one barrier |
| `resonance` | `p0 = 1.10...1.80`, step 0.01 | Double-barrier resonant peak |

For Q# versus Python use the same physical cases with both solvers. This may
take hours because QDK exports a complete state history at every time step:

```powershell
python campaigns\presentation\run_campaign.py convergence --solver both --qubits 7 8 9 10 --save-histories --output results\presentation\convergence-qsharp
```

Start a long Q# campaign with a short proof run first:

```powershell
.\.venv\Scripts\python.exe campaigns\presentation\run_campaign.py convergence --solver both --qubits 7 --steps 10 --output results\presentation\smoke
```

That smoke run confirms the Q# pipeline only; ten steps are intentionally too
short to estimate T/R. Omit `--steps` for the physical campaigns.

After interruption, preserve the same output directory and add `--resume`:

```powershell
.\.venv\Scripts\python.exe campaigns\presentation\run_campaign.py convergence --solver both --qubits 7 8 9 10 --save-histories --output results\presentation\convergence-qsharp --resume
```

Use `--qubits` and `--momenta` to narrow a run or create a new series. For
example, `--momenta 1.20 1.39 1.65` reproduces a compact resonance comparison.
