"""Collect the result tables behind the thesis numbers into ``results/``.

Reads the run folders under notebooks/runs/ (copies of the campaign output) and writes
results/fullyear/<plan>/, results/training/<run>/, results/summary/*.csv and results/rq3/.

Usage:
  python scripts/build_results.py                 # all tables
  python scripts/build_results.py --skip-judges   # without re-running the judge statistics
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "notebooks" / "runs"
OUT = REPO / "results"
PLANS = {  # plan -> local run folder
    "record": "spark_fullyear", "battery_seed7": "spark_fullyear_seed7",
    "battery_seed123": "spark_fullyear_seed123", "n3new": "spark_fullyear_n3new",
    "n2": "spark_fullyear_n2", "n5": "spark_fullyear_n5", "weather": "spark_fullyear_weather",
    "scenarios": "spark_fullyear_scenarios", "pricelevel": "spark_fullyear_pricelevel",
}
# Trained replicates of the student: arm -> (grid, label, adapter folder).
REPLICATES = {
    "a2f": ("11", "seed 42, of record (Colab L4)", "A2F2ep"),
    "a2f_s42": ("11", "seed 42, retrained", "A2F2ep_seed42"),
    "a2f_s7": ("11", "seed 7", "A2F2ep_seed7"),
    "a2f_s123": ("11", "seed 123", "A2F2ep_seed123"),
    "a2f21t_s42": ("21", "seed 42", "A2F2ep_21bin_term_seed42"),
    "a2f21t_s7": ("21", "seed 7", "A2F2ep_21bin_term_seed7"),
    "a2f21t_s123": ("21", "seed 123", "A2F2ep_21bin_term_seed123"),
}
RATIO_COLS = {"C  — cost": "C", "G  — carbon": "G", "R  — ramping": "R", "1L — load factor": "1L",
              "Phase I (C+G)/2": "PhaseI", "Combined (C+G+D)/3": "Combined"}

log = logging.getLogger("build_results")


def read_ratios(run: Path, district: str) -> pd.DataFrame:
    """The campaign's challenge-ratio table for one district, short column names."""
    return pd.read_csv(run / f"year_comparison_{district}.csv", index_col=0).rename(columns=RATIO_COLS)


def read_abs(run: Path, district: str) -> pd.DataFrame:
    """The campaign's absolute table for one district."""
    return pd.read_csv(run / f"year_absolute_{district}.csv", index_col=0)


def capture(ab: pd.DataFrame, policy: str) -> tuple[float, float]:
    """Share (%) of the expert's cost and carbon saving that ``policy`` captures."""
    return (100 * ab.loc[policy, "cost savings (USD)"] / ab.loc["sac", "cost savings (USD)"],
            100 * ab.loc[policy, "carbon savings (kgCO2)"] / ab.loc["sac", "carbon savings (kgCO2)"])


def districts(run: Path) -> list[str]:
    """District names that have a year table in a run folder."""
    return sorted(p.stem[len("year_comparison_"):] for p in run.glob("year_comparison_*.csv"))


def eval_ratios(path: Path) -> dict:
    """Challenge ratios from one ``eval.json`` (replay outputs), short names."""
    d = json.loads(path.read_text())
    ch = d.get("challenge", d)
    return {RATIO_COLS.get(k, k): v for k, v in ch.items() if k in RATIO_COLS}


def copy_fullyear() -> None:
    """Per plan: the year tables, the 21-token ceiling and (price plan) the uncapped replay."""
    for plan, folder in PLANS.items():
        run, dest = RUNS / folder, OUT / "fullyear" / plan
        if not run.exists():
            log.warning("missing %s", run)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for f in [*run.glob("year_*.csv"), *run.glob("seasonal_*.csv")]:
            shutil.copy2(f, dest / f.name)
        rows = [{"replay": q.name, "district": e.parent.name, **eval_ratios(e)}
                for q in sorted(run.glob("sac_q10i*")) for e in sorted(q.glob("*/eval.json"))]
        if rows:
            pd.DataFrame(rows).to_csv(dest / "ceiling21.csv", index=False)
        unc = run / "uncapped"
        if unc.exists():
            rows = [{"policy": p.name, "district": e.parent.name, **eval_ratios(e)}
                    for p in sorted(unc.iterdir()) if p.is_dir() for e in sorted(p.glob("*/eval.json"))]
            pd.DataFrame(rows).to_csv(dest / "uncapped.csv", index=False)
        log.info("fullyear/%s: %d districts", plan, len(districts(run)))


def copy_training() -> None:
    """Per trained adapter: probe table, validation history, publish metadata."""
    for d in sorted((RUNS / "sft_seeds").iterdir()) if (RUNS / "sft_seeds").exists() else []:
        dest = OUT / "training" / d.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in ("probe_table.csv", "val_history.json", "variant.json"):
            if (d / f).exists():
                shutil.copy2(d / f, dest / f)
    for d in sorted((RUNS / "adapters_meta").iterdir()) if (RUNS / "adapters_meta").exists() else []:
        dest = OUT / "training" / "published" / d.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            shutil.copy2(f, dest / f.name)
    log.info("training: %d runs", len(list((OUT / "training").glob("*"))))


def seed_variance() -> None:
    """Every trained replicate, every district of the run of record; mean ± s.d. per grid."""
    run = RUNS / PLANS["record"]
    rows = []
    for d in ("unseen", "train012", "train345"):
        rat, ab = read_ratios(run, d), read_abs(run, d)
        for arm, (grid, label, adapter) in REPLICATES.items():
            if arm not in rat.index:
                continue
            meta = RUNS / "adapters_meta" / adapter / "publish_meta.json"
            step = json.loads(meta.read_text()).get("step") if meta.exists() else None
            cc, cg = capture(ab, arm)
            rows.append({"district": d, "grid": grid, "replicate": label, "arm": arm, "selected_step": step,
                         **rat.loc[arm, list(RATIO_COLS.values())].round(4).to_dict(),
                         "cost_capture_pct": round(cc, 1), "carbon_capture_pct": round(cg, 1)})
    df = pd.DataFrame(rows)
    stats = []
    for (d, grid), g in df.groupby(["district", "grid"]):
        pool = g  # the 11-token sample includes the adapter of record
        stats.append({"district": d, "grid": grid, "replicate": f"mean ± s.d. (n={len(pool)})",
                      **{k: f"{pool[k].mean():.3f} ± {pool[k].std(ddof=1):.3f}" if len(pool) > 1 else f"{pool[k].mean():.3f}"
                         for k in [*RATIO_COLS.values(), "cost_capture_pct", "carbon_capture_pct"]}})
    pd.concat([df, pd.DataFrame(stats)], ignore_index=True).to_csv(OUT / "summary" / "seed_variance.csv", index=False)
    log.info("seed_variance: %d replicate rows", len(df))


def decision_agreement() -> None:
    """Share of identical actions on the unseen district between pairs of adapters (needs tapes)."""
    run = RUNS / PLANS["record"]
    arms = [a for a in [*REPLICATES, "a2f_fullprec"] if (run / a / "tape.jsonl").exists()]
    acts = {a: np.array([json.loads(line)["actions"][0] for line in open(run / a / "tape.jsonl")]) for a in arms}
    rows = [{"a": a, "b": b, "identical_pct": round(100 * float(np.isclose(acts[a], acts[b]).mean()), 1)}
            for a, b in itertools.combinations(arms, 2)]
    pd.DataFrame(rows).to_csv(OUT / "summary" / "decision_agreement.csv", index=False)
    log.info("decision_agreement: %d pairs over %s", len(rows), arms)


def pooled_capture() -> None:
    """Capture of the expert's saving pooled over each plan's districts, for every policy present."""
    rows = []
    for plan, folder in PLANS.items():
        run = RUNS / folder
        if not run.exists():
            continue
        tabs = {d: read_abs(run, d) for d in districts(run)}
        if plan == "scenarios":  # the earlier peak makes no-control earn money: report it apart
            tabs = {d: t for d, t in tabs.items() if "tariff_early" not in d}
        policies = set.intersection(*(set(t.index) for t in tabs.values()))
        sac_c = sum(t.loc["sac", "cost savings (USD)"] for t in tabs.values())
        sac_g = sum(t.loc["sac", "carbon savings (kgCO2)"] for t in tabs.values())
        for p in sorted(policies - {"no_control"}):
            rows.append({"plan": plan, "districts": len(tabs), "policy": p,
                         "cost_capture_pct": round(100 * sum(t.loc[p, "cost savings (USD)"] for t in tabs.values()) / sac_c, 1),
                         "carbon_capture_pct": round(100 * sum(t.loc[p, "carbon savings (kgCO2)"] for t in tabs.values()) / sac_g, 1)})
    pd.DataFrame(rows).to_csv(OUT / "summary" / "pooled_capture.csv", index=False)
    log.info("pooled_capture: %d rows", len(rows))


def rq3(skip_judges: bool) -> None:
    """Layer-1 checks and the faithfulness summary; then the judge statistics."""
    dest = OUT / "rq3"
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("rationale_summary.csv", "rationale_claims.csv"):
        for plan in ("record", "weather"):
            src = RUNS / PLANS[plan] / f
            if src.exists():
                shutil.copy2(src, dest / f"{plan}_{f}")
    fs = RUNS / "rationale_faithfulness" / "summary.json"
    if fs.exists():
        shutil.copy2(fs, dest / "faithfulness_summary.json")
    for b in ("rationale_judge_v2", "rationale_judge_v2b"):
        if (RUNS / b / "judge_key.csv").exists():
            shutil.copy2(RUNS / b / "judge_key.csv", dest / f"{b}_key.csv")
    if not skip_judges:
        subprocess.run([sys.executable, str(REPO / "scripts" / "rationale_judge_agreement.py"),
                        "--out", str(dest)], check=True)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skip-judges", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    copy_fullyear()
    copy_training()
    seed_variance()
    decision_agreement()
    pooled_capture()
    rq3(args.skip_judges)
    log.info("results written to %s", OUT)


if __name__ == "__main__":
    main()
