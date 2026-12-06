"""Run the full evaluation.   python main.py   (add --quick for a short run)"""
import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fog_model
from simulation import (BASELINES, CLASSES, METHODS, run, summarize,
                        train_predictor)

LOADS = [50, 100, 200, 300, 400, 500, 600, 700]
RUNS = 10
EXTRA = ["LA-FNS + ML", "LA-FNS (no load filter)"]    # ablation only
OUT = "results"


def one_setting(job):
    """All methods for one (load, seed) pair."""
    load, seed = job
    model = train_predictor(load, seed)
    rows = []
    for method in METHODS + EXTRA:
        if method == "LA-FNS (no load filter)":
            fog_model.RHO_MAX = 1.0
            gw = run("LA-FNS", load, seed)
            fog_model.RHO_MAX = 0.8
        else:
            needs_model = method in ("Full system", "LA-FNS + ML")
            gw = run(method, load, seed, model if needs_model else None)
        rows.append(dict(method=method, load=load, seed=seed,
                         mape=model.mape * 100, corr=model.corr,
                         **summarize(gw)))
    return rows


def table(res, title, key, methods, loads, fmt="{:9.1f}"):
    print(f"\n{title}")
    print(f"{'Method (req/s)':26}" + "".join(f"{l:>9}" for l in loads))
    for m in methods:
        print(f"{m:26}" + "".join(fmt.format(res[m, l][key]) for l in loads))


def plot(res, key, ylabel, name, methods, loads, log=False):
    plt.figure(figsize=(7, 4.2))
    for m in methods:
        plt.plot(loads, [res[m, l][key] for l in loads],
                 marker="o", ms=4, label=m,
                 lw=2.4 if m in ("LA-FNS", "Full system") else 1.2,
                 ls="--" if m in BASELINES else "-")
    if log:
        plt.yscale("log")
    plt.xlabel("Average arrival rate (requests/s)")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3, which="both")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=200)
    plt.close()


def main():
    quick = "--quick" in sys.argv
    loads = [100, 300, 600] if quick else LOADS
    runs = 2 if quick else RUNS
    os.makedirs(OUT, exist_ok=True)
    jobs = [(l, s) for l in loads for s in range(runs)]
    with Pool() as pool:
        rows = [r for chunk in pool.map(one_setting, jobs) for r in chunk]

    with open(os.path.join(OUT, "all_runs.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    res = {}                                  # average over the runs
    for m in METHODS + EXTRA:
        for l in loads:
            group = [r for r in rows if r["method"] == m and r["load"] == l]
            res[m, l] = {k: float(np.mean([g[k] for g in group]))
                         for k in group[0] if k != "method"}

    print(f"Simulation: 10 fog nodes, {runs} runs per setting, "
          f"classes: {', '.join(CLASSES)}")
    table(res, "Mean end-to-end latency (ms)", "e2e", METHODS, loads)
    table(res, "95th percentile end-to-end latency (ms)", "p95",
          METHODS, loads)
    table(res, "Mean task completion time (ms)", "completion", METHODS, loads)
    table(res, "Deadline-miss rate (%)", "miss", METHODS, loads)

    for proposed in ("LA-FNS", "Full system"):
        print(f"\nReduction in mean latency by {proposed} (%), Eq. (6)")
        print(f"{'Compared with':26}" + "".join(f"{l:>9}" for l in loads))
        for b in BASELINES:
            vals = [(res[b, l]["e2e"] - res[proposed, l]["e2e"])
                    / res[b, l]["e2e"] * 100 for l in loads]
            print(f"{b:26}" + "".join(f"{v:9.1f}" for v in vals))

    for k in CLASSES:
        table(res, f"Mean end-to-end latency, {k} requests (ms)",
              "e2e_" + k, METHODS, loads)
        table(res, f"Deadline-miss rate, {k} requests (%)",
              "miss_" + k, METHODS, loads)

    print("\nMeta-Selector: share of requests per strategy (%)")
    for k in ("nearest", "rr", "lafns", "ml", "cloud"):
        print(f"{k:26}" + "".join(
            f"{res['Full system', l]['share_' + k]:9.1f}" for l in loads))
    table(res, "Decision time per request (microseconds)", "decision_us",
          METHODS, loads)
    table(res, "Requests resent to the backup node (%)", "resend",
          ["LA-FNS", "Full system"], loads, "{:9.2f}")

    print("\nQueue forecast (ridge regression)")
    for label, key in (("Validation MAPE (%)", "mape"),
                       ("Daily profile correlation", "corr")):
        print(f"{label:26}" + "".join(
            f"{res['Full system', l][key]:9.2f}" for l in loads))

    ablation = ["LA-FNS", "LA-FNS + ML", "LA-FNS (no load filter)"]
    table(res, "Ablation: mean end-to-end latency (ms)", "e2e",
          ablation, loads)
    table(res, "Ablation: deadline-miss rate (%)", "miss", ablation, loads)
    table(res, "Ablation: requests sent to cloud (%)", "share_cloud",
          ablation + ["Full system"], loads)

    plot(res, "e2e", "Mean end-to-end latency (ms, log scale)",
         "latency_vs_load.png", METHODS, loads, log=True)
    plot(res, "miss", "Deadline-miss rate (%)", "miss_vs_load.png",
         METHODS, loads)
    plot(res, "e2e", "Mean end-to-end latency (ms, log scale)",
         "ablation.png", ablation + ["Least loaded", "Full system"],
         loads, log=True)
    print(f"\nGraphs and all_runs.csv saved in '{OUT}/'")


if __name__ == "__main__":
    main()
