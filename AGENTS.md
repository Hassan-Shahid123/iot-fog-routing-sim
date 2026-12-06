# AGENTS.md

Concise guide for AI coding agents working in this repository.

## Project Overview & Tech Stack

- **Purpose**: Discrete-event simulation and evaluation of fog-node selection strategies for IoT/healthcare workloads (`alarm`, `routine`, `ecg`), modeled as `sensors -> gateway -> fog -> user` with cloud fallback.
- **Language**: Python 3 (standard library: `abc`, `collections`, `csv`, `dataclasses`, `multiprocessing`, `os`, `sys`, `time`).
- **Dependencies** (`requirements.txt`): `numpy`, `simpy`, `matplotlib` (uses headless `Agg` backend in `main.py`).
- **Scope**: Standalone local simulation scripts. No build system, database, HTTP/network API, automated test suite, or prior documentation files.

## Directory Structure & Important Files

Flat root layout with generated outputs in `results/`:

| File | Role |
| --- | --- |
| `fog_model.py` | `Task` and `Node` dataclasses, `V = 2e8` (m/s), `RHO_MAX = 0.8`, latency helpers (`latency_parts`, `t_total`), and safety filter (`usable`). |
| `predictor.py` | 7-feature vector builder `features()` and `QueuePredictor` (per-node ridge regression, `lam=1e-2`, 80/20 validation MAPE on `y > 0.01`, day-to-day arrival correlation, `update`, `book`, `queue`). |
| `strategies.py` | `Strategy` ABC (`keeps_backup = False`), Meta-Selector strategies (`Nearest`, `RoundRobin`, `LAFNS`, `PredictiveLAFNS`), and comparison baselines (`RandomNode`, `PlainNearest`, `FastestCPU`, `LeastLoaded`). |
| `meta_selector.py` | `Decision` dataclass, rule thresholds (`T_FAST=0.05`, `C_LIGHT=10e6`, `D_LIGHT=1e5`, `RHO_LIGHT=0.5`, `CORR_MIN=0.7`, `MAPE_MAX=0.15`), and `MetaSelector` (`choose`, `route`). |
| `simulation.py` | SimPy engine (`FogServer`, `Gateway`, `make_nodes`, `run`, `train_predictor`, `summarize`), workload config (`CLASSES`), simulation constants (`DURATION=60.0`, `DAY=30.0`, `WARMUP=5.0`, `STATUS=1.0`, `N_NODES=10`, `SENSOR_PROC=0.002`, `WIRELESS_RATE=50e6`, `CLOUD`), and method lists (`BASELINES`, `PROPOSED`, `METHODS`). |
| `main.py` | Parallel evaluation runner (`multiprocessing.Pool`) across `LOADS = [50, 100, 200, 300, 400, 500, 600, 700]` and `RUNS = 10` (or `[100, 300, 600]` × `2` with `--quick`), ablation methods (`EXTRA`), stdout tables, CSV export, and 3 Matplotlib plots. |
| `demo.py` | Deterministic 4-node (`A`–`D`) worked example showing latency parts, `MetaSelector` rules, baseline reductions, load booking, round-robin order, node failure, and overload cloud fallback. |
| `requirements.txt` | Python package list (`numpy`, `simpy`, `matplotlib`). |
| `results/` | Generated artifacts: `all_runs.csv`, `output.txt`, `demo_output.txt`, `latency_vs_load.png`, `miss_vs_load.png`, `ablation.png`. |

## Architecture & Major Modules

- **Module Dependency Flow**:
  - `fog_model`, `predictor` (leaf modules) → `strategies` → `meta_selector` → `simulation` → `main`
  - `demo` → `fog_model`, `meta_selector`
- **Latency Model** (`fog_model.py`):
  - `latency_parts(n, t, q=None)` returns `(Ttx, Tprop, Tqueue, Tproc)` = `(t.D / n.R, 2 * n.d / V, q / n.f, t.C / n.f)`, where `q` defaults to `n.Q`. `t_total` returns their sum.
- **Two-Level Routing** (`meta_selector.py` & `strategies.py`):
  - **Safety filter**: `usable(nodes, t)` retains nodes where `n.up and n.rho <= RHO_MAX and n.mem >= t.m`. An empty pool triggers cloud fallback `Decision(None, "cloud", "-")`. (Note: basic baselines in `Gateway.decide` only filter on `n.up and n.mem >= task.m`.)
  - **Rule priority** (`MetaSelector.choose`, top-to-bottom):
    - `P1`: `task.Tmax < T_FAST` → `"nearest"`
    - `P2`: `task.C <= C_LIGHT and task.D <= D_LIGHT and ctx["mean_rho"] <= RHO_LIGHT` → `"rr"`
    - `P3`: `"ml" in self.s and ctx.get("corr", 0) >= CORR_MIN and ctx.get("mape", 1) <= MAPE_MAX` → `"ml"`
    - `P4`: default fallback → `"lafns"`
  - **LA-FNS & Backup Resend**: `LAFNS` and `PredictiveLAFNS` set `keeps_backup = True`, pick the minimum-latency node with a 5% band (`<= 1.05 * best`) tie-broken by fewer `hops`, and record the runner-up in `Decision.backup`. In `Gateway.handle`, if the primary node does not complete within `2 * d.estimate`, the request is also sent to `d.backup`.
- **Simulation & State Updates** (`simulation.py` & `predictor.py`):
  - **Optimistic booking**: `MetaSelector.route` and `Gateway.decide` increment `node.Q += task.C` immediately on selection; `Gateway.handle` also calls `model.book(node.name, task.C)`. Completion in `Gateway.send` decrements `node.Q` / `model.book(..., -task.C)` and updates link rate via EWMA (`node.R = 0.9 * node.R + 0.1 * rate`).
  - **Status loop**: `Gateway.status_reports` runs every `STATUS = 1.0` s, overwriting `n.up`, `n.Q`, and `n.rho` from `FogServer.snapshot()`, logging `(x, queue)` pairs, and calling `model.update(n.name, x)`.
  - **Paired RNG streams** (`run`): `topo` (`1000 + seed`), `work` (`2000 + seed`, thinned sinusoidal Poisson arrivals + CPU factor `U[0.8, 1.2]`), and `noise` (`3000 + seed`, link-rate factor `U[0.9, 1.1]`). `train_predictor` fits `QueuePredictor` on a `4 * DAY` `"LA-FNS"` run using `seed + 500`.

## Coding Conventions & Naming Patterns

- **Naming**: `ALL_CAPS` for module constants, `PascalCase` for classes/dataclasses, `snake_case` for functions/methods.
- **Domain Identifiers**: `Task` and `Node` fields use single-letter/equation symbols (`D`, `C`, `m`, `Tmax`, `d`, `R`, `f`, `Q`, `rho`).
- **Units**: Internal calculations use SI units (`bits`, `bits/s`, `cycles`, `cycles/s`, `m`, `m/s`, `s`), except memory (`m`, `mem`) in `MB`. Reported metrics in `summarize` / `main.py` convert latencies to `ms`, decision overhead to `µs`, and rates/shares to `%`.
- **Imports & Typing**: Flat top-level module imports (expects working directory to be repo root). Type annotations appear only on `@dataclass` fields in `fog_model.py` and `meta_selector.py`.

## Install, Run, Build & Test

- **Install dependencies**:
  ```bash
  pip install -r requirements.txt
  ```
- **Run worked example** (fast, deterministic):
  ```bash
  python3 demo.py
  ```
- **Run quick evaluation** (`loads=[100, 300, 600]`, `runs=2`):
  ```bash
  python3 main.py --quick
  ```
- **Run full evaluation** (`loads=[50..700]`, `runs=10`):
  ```bash
  python3 main.py
  ```
- **Build**: None required (interpreted Python).
- **Test / Verification**: No automated test framework exists. Verify behavioral changes by running `python3 demo.py` (compare against `results/demo_output.txt`) and `python3 main.py --quick`.

## Data Outputs, Database & API Conventions

- **Database / Migrations / HTTP API**: None.
- **CSV Schema** (`results/all_runs.csv`): One row per `(method, load, seed)` with columns:
  `method, load, seed, mape, corr, e2e, p95, completion, miss, decision_us, resend, at_risk, e2e_alarm, miss_alarm, e2e_routine, miss_routine, e2e_ecg, miss_ecg, share_nearest, share_rr, share_lafns, share_ml, share_cloud`.

## Development Rules & Constraints

- **Global `RHO_MAX` mutation**: `main.py:one_setting` toggles `fog_model.RHO_MAX = 1.0` and back to `0.8` for the `"LA-FNS (no load filter)"` ablation. This relies on sequential execution within each `Pool` worker; do not run methods concurrently inside the same process without parameterizing `RHO_MAX`.
- **In-place `Node` mutation**: `MetaSelector.route`, `Gateway.decide`, and `Gateway.send` mutate `node.Q` and `node.R` in place. Pass fresh `Node` instances for each independent run or scenario.
- **`Strategy` contract**: Any strategy with `keeps_backup = True` must implement `estimate(n, task, ctx)` in addition to `select(task, nodes, ctx)`.
- **RNG seed pairing**: Keep the `1000+seed` / `2000+seed` / `3000+seed` separation and `seed+500` training offset intact so methods are compared on identical topologies and arrivals.
- **Headless plotting**: Keep `matplotlib.use("Agg")` before `import matplotlib.pyplot as plt` in `main.py`.
- **Working directory & output overwrite**: Run commands from the repository root (`OUT = "results"` is relative). Running `main.py` or `main.py --quick` overwrites `results/all_runs.csv`, `results/latency_vs_load.png`, `results/miss_vs_load.png`, and `results/ablation.png`.

## Security & Environment Variables

- **Environment variables**: None required or read.
- **Security**: Purely offline local simulation with no network calls, credentials, or external input parsing beyond checking `"--quick" in sys.argv`. Writes only to local `results/`.
