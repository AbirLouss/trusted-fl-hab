"""Reproduce the baseline comparisons of the article.

    python scripts/run_experiments.py --exp paradigms     # persistence, climatology, local, centralized, FedAvg, FedYogi
    python scripts/run_experiments.py --exp aggregators   # the eight aggregation strategies
    python scripts/run_experiments.py --exp inputs        # with and without past bloom values

Results are written to results/<exp>_errors.csv and results/<exp>_events.csv (one row per client, model and run).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trustedfl.config import SEEDS                                    # noqa: E402
from trustedfl.data import load_all                                   # noqa: E402
from trustedfl.evaluation import climatology, evaluate, nets_preds, persistence   # noqa: E402
from trustedfl.training import AGGREGATORS, run_central, run_fl, run_local         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="paradigms", choices=["paradigms", "aggregators", "inputs"])
ap.add_argument("--data", default="data")
ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
os.makedirs("results", exist_ok=True)
err, ev = [], []


def add(model, seed, clients, preds):
    e, v = evaluate(model, seed, clients, *preds)
    err.extend(e)
    ev.extend(v)


C = load_all(a.data)
for c in C:
    print(f"{c.name}: {c.n_rows} sampling dates, train {len(c.ytr)}, validation {len(c.yva)}, test {len(c.yte)}")
add("Persistence", 0, C, ([persistence(c) for c in C], [None] * len(C)))
add("Climatology", 0, C, ([climatology(c) for c in C], [climatology(c, "va") for c in C]))

for s in seeds:
    if a.exp == "paradigms":
        add("Local", s, C, nets_preds(run_local(C, seed=s), C))
        add("Centralized", s, C, nets_preds(run_central(C, seed=s), C))
        add("FedAvg", s, C, nets_preds(run_fl(C, "fedavg", seed=s)["nets"], C))
        add("FedYogi", s, C, nets_preds(run_fl(C, "fedyogi", seed=s)["nets"], C))
    elif a.exp == "aggregators":
        for k in AGGREGATORS:
            add(k, s, C, nets_preds(run_fl(C, k, seed=s)["nets"], C))
    else:
        E = [c for c in load_all(a.data)]
        for c in E:
            c.without_history()
        add("Full, local", s, C, nets_preds(run_local(C, seed=s), C))
        add("Full, FedYogi", s, C, nets_preds(run_fl(C, "fedyogi", seed=s)["nets"], C))
        add("Environment-driven, local", s, E, nets_preds(run_local(E, seed=s), E))
        add("Environment-driven, FedYogi", s, E, nets_preds(run_fl(E, "fedyogi", seed=s)["nets"], E))
    pd.DataFrame(err).to_csv(f"results/{a.exp}_errors.csv", index=False)
    pd.DataFrame(ev).to_csv(f"results/{a.exp}_events.csv", index=False)
    print(f"run {s} done", flush=True)

r = pd.DataFrame(err).groupby(["model", "seed"])[["RMSE", "MASE"]].mean().groupby("model")
print(pd.concat([r.mean().add_suffix(" mean"), r.std().add_suffix(" sd")], axis=1).round(4).to_string())
