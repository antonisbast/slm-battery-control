"""Seasonal and monthly KPIs cut from the full-year trajectories with CityLearn's cost functions
(series from scripts/full_kpis_replay.py). The Year row must reproduce each eval.json.

Usage:  python scripts/seasonal_kpis.py [--run-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from citylearn.cost_function import CostFunction

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATASET = "citylearn_challenge_2022_phase_all"
DISTRICTS = {"unseen": [6, 7, 8], "train012": [0, 1, 2], "train345": [3, 4, 5]}
POLICIES = ("no_control", "rbc", "sac", "sac_quantised", "a2f", "base", "base_cot", "pr2f", "justify")
SEASONS = {"Winter (DJF)": (12, 1, 2), "Spring (MAM)": (3, 4, 5),
           "Summer (JJA)": (6, 7, 8), "Autumn (SON)": (9, 10, 11)}
MONTHS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
          7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
NET, COST, EM = ("net_electricity_consumption", "net_electricity_consumption_cost",
                 "net_electricity_consumption_emission")


def month_of_step(n: int) -> np.ndarray:
    """Calendar month of each simulation step (this dataset's year runs Aug -> Jul)."""
    from src.env import make_env
    env = make_env(buildings=[0], schema_id=DATASET)
    return np.asarray(env.buildings[0].energy_simulation.month, dtype=int)[:n]


def segments(mask: np.ndarray) -> list[np.ndarray]:
    """Contiguous index runs of a boolean mask."""
    idx = np.flatnonzero(mask)
    return np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1) if idx.size else []


def ramping(series: np.ndarray, mask: np.ndarray) -> float:
    """CityLearn ramping, summed over the contiguous runs of the slice."""
    return float(sum(CostFunction.ramping(series[seg])[-1] for seg in segments(mask) if seg.size > 1))


def one_minus_lf(series: np.ndarray, mask: np.ndarray) -> float:
    """CityLearn's daily 1 - load factor over a slice, per contiguous run, day-weighted."""
    vals, weights = [], []
    for seg in segments(mask):
        if seg.size == 0:
            continue
        vals.append(CostFunction.one_minus_load_factor(series[seg], window=24)[-1])
        weights.append(int(np.ceil(seg.size / 24)))
    return float(np.average(vals, weights=weights)) if vals else float("nan")


def score(s: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float]:
    """Challenge ratios and totals for one slice, aggregated as evaluate_v2 does.

    C is a district ratio; G is the mean of per-building ratios.
    """
    n_b = sum(1 for k in s if k.startswith("b") and k.endswith(f"{NET}__control"))
    cost_c = float(s[f"{COST}__control"][mask].sum())
    cost_b = float(s[f"{COST}__baseline"][mask].sum())
    C = cost_c / cost_b if cost_b else np.nan
    per_building = []
    for i in range(n_b):
        c = CostFunction.carbon_emissions(s[f"b{i}_{EM}__control"][mask])[-1]
        b = CostFunction.carbon_emissions(s[f"b{i}_{EM}__baseline"][mask])[-1]
        per_building.append(c / b if b else np.nan)
    G = float(np.mean(per_building))
    R = ramping(s[f"{NET}__control"], mask) / ramping(s[f"{NET}__baseline"], mask)
    L = one_minus_lf(s[f"{NET}__control"], mask) / one_minus_lf(s[f"{NET}__baseline"], mask)
    net = s[f"{NET}__control"][mask]
    return {"C": C, "G": G, "R": R, "1L": L, "Phase I": (C + G) / 2,
            "Combined": (C + G + (R + L) / 2) / 3,
            "cost (USD)": cost_c, "carbon (kgCO2)": float(s[f"{EM}__control"][mask].sum()),
            "import (kWh)": float(np.clip(net, 0, None).sum()),
            "export (kWh)": float(-np.clip(net, None, 0).sum()),
            "C valid": bool(s[f"{NET}__baseline"][mask].sum() > 0)}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", default=str(REPO / "notebooks/runs/spark_fullyear"))
    args = ap.parse_args()
    run = Path(args.run_dir)

    worst, worst_at = 0.0, ""
    for d in DISTRICTS:
        pols = [p for p in POLICIES if (run / p / d / "series_kpi.npz").exists()]
        if not pols:
            continue
        series = {p: dict(np.load(run / p / d / "series_kpi.npz")) for p in pols}
        n = len(series[pols[0]][f"{NET}__control"])
        month = month_of_step(n)
        periods = {"Year": np.ones(n, bool)}
        periods.update({k: np.isin(month, v) for k, v in SEASONS.items()})
        periods.update({MONTHS[m]: month == m for m in range(1, 13)})

        rows = []
        for period, mask in periods.items():
            for p in pols:
                r = score(series[p], mask)
                rows.append({"district": d, "period": period, "hours": int(mask.sum()),
                             "policy": p, **r})
                if period == "Year":
                    saved = json.loads((run / p / d / "eval.json").read_text())["challenge"]
                    for key, mine in (("C  — cost", r["C"]), ("G  — carbon", r["G"]),
                                      ("R  — ramping", r["R"]), ("1L — load factor", r["1L"])):
                        if abs(mine - saved[key]) > worst:
                            worst, worst_at = abs(mine - saved[key]), f"{p}/{d} {key}"
        pd.DataFrame(rows).to_csv(run / f"seasonal_{d}.csv", index=False)
    print(f"validation: largest deviation of the recomputed YEAR ratios from eval.json = "
          f"{worst:.2e} ({worst_at})")
    print(f"written: {run}/seasonal_<district>.csv")


if __name__ == "__main__":
    main()
