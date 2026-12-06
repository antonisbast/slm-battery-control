"""RQ3: agreement between the three rationale judges (and human raters), and rubric scores per source.

Inputs: rationale_judge_v2{,b}/judge_key.csv, judge_claude_v2.csv and the two scripted judges'
score files (rationale_judge_api.py); human_scores_<rater>.csv if present.
Outputs (``--out``, default results/rq3/): judges_merged, judges_median3, agreement,
self_consistency, scores_by_source, leads, and the human_* tables (CSV).

Usage:
  python scripts/rationale_judge_agreement.py
"""
from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "notebooks" / "runs"
CRITERIA = ("grounding", "consistency", "soundness", "coverage", "acceptability")
JUDGES = {  # name -> score files (both batches for judge 1)
    "claude": [RUNS / "rationale_judge_v2/judge_claude_v2.csv", RUNS / "rationale_judge_v2b/judge_claude_v2.csv"],
    "kimi": [RUNS / "rationale_judge_v2/moonshot_kimi-k3_scores.csv"],
    "deepseek": [RUNS / "rationale_judge_v2/deepseek_deepseek-flash_scores.csv"],
}
KEYS = [RUNS / "rationale_judge_v2/judge_key.csv", RUNS / "rationale_judge_v2b/judge_key.csv"]
SOURCES = ("pr2f", "pr2f_w", "justify", "base_cot")  # reasoning student, its weather runs, act-then-justify, base
N_BOOT, SEED = 2000, 0

log = logging.getLogger("judge_agreement")


def load_scores(files: list[Path]) -> pd.DataFrame:
    """Scores of one judge, ids as index; NA -> NaN; repeats (``#2``) kept as separate rows."""
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    for c in CRITERIA:
        df[c] = pd.to_numeric(df[c].replace({"NA": np.nan}), errors="coerce")
    return df.set_index("id")[list(CRITERIA)]


def qwk(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    """Quadratic-weighted Cohen's kappa for two raters on categories 0..k-1."""
    o = np.zeros((k, k))
    for x, y in zip(a.astype(int), b.astype(int)):
        o[x, y] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / (w * e).sum()) if (w * e).sum() > 0 else float("nan")


def ordinal_alpha(data: np.ndarray, k: int = 3) -> float:
    """Krippendorff's alpha, ordinal metric, for an items x raters array with NaN as missing."""
    c = np.zeros((k, k))
    for row in data:
        v = row[~np.isnan(row)].astype(int)
        m = len(v)
        if m < 2:
            continue
        for i, j in itertools.permutations(range(m), 2):
            c[v[i], v[j]] += 1.0 / (m - 1)
    n_c = c.sum(1)
    n = n_c.sum()
    delta = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            lo, hi = min(a, b), max(a, b)
            delta[a, b] = (n_c[lo:hi + 1].sum() - (n_c[a] + n_c[b]) / 2) ** 2
    d_o = (c * delta).sum()
    d_e = (np.outer(n_c, n_c) * delta).sum() / (n - 1)
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def gwet_ac2(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    """Gwet's AC2 with quadratic weights for two raters on categories 0..k-1."""
    a, b = a.astype(int), b.astype(int)
    w = 1 - (np.subtract.outer(np.arange(k), np.arange(k)) / (k - 1)) ** 2
    pa = float(w[a, b].mean())
    pi = np.array([((a == q).mean() + (b == q).mean()) / 2 for q in range(k)])
    pe = w.sum() / (k * (k - 1)) * float((pi * (1 - pi)).sum())
    return (pa - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_ci(values: np.ndarray, stat: "Callable[[np.ndarray], float]", rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap 95 % interval of ``stat`` over rows of ``values``."""
    n = len(values)
    s = [stat(values[rng.integers(0, n, n)]) for _ in range(N_BOOT)]
    return float(np.nanpercentile(s, 2.5)), float(np.nanpercentile(s, 97.5))


def pair_row(a: str, b: str, c: str, pair: np.ndarray, rng: np.random.Generator) -> dict:
    """Agreement of two raters on one criterion: n, weighted kappa with a bootstrap interval,
    Gwet's AC2, exact agreement and agreement within one point."""
    lo, hi = boot_ci(pair, lambda p: qwk(p[:, 0], p[:, 1]), rng)
    d = np.abs(pair[:, 0] - pair[:, 1])
    return {"rater": a, "against": b, "criterion": c, "n": len(pair),
            "qwk": round(qwk(pair[:, 0], pair[:, 1]), 3), "qwk_ci": f"[{lo:.2f}, {hi:.2f}]",
            "ac2": round(gwet_ac2(pair[:, 0], pair[:, 1]), 3),
            "exact": round(float((d == 0).mean()), 3), "within_one": round(float((d <= 1).mean()), 3)}


def human_agreement(key: pd.DataFrame, judges: dict[str, pd.DataFrame], rng: np.random.Generator,
                    out: Path) -> None:
    """Human raters against the model judges and each other; writes the human_* tables."""
    raters: dict[str, list[Path]] = {}
    for d in (RUNS / "rationale_judge_v2", RUNS / "rationale_judge_v2b"):
        for f in sorted(d.glob("human_scores_*.csv")):
            raters.setdefault(f.stem.removeprefix("human_scores_"), []).append(f)
    if not raters:
        log.info("no human scores yet (rationale_judge_v2{,b}/human_scores_<rater>.csv)")
        return
    humans = {}
    for name, files in raters.items():
        s = load_scores(files)
        humans[name] = s[s.notna().sum(axis=1) >= len(CRITERIA) - 1]  # grounding may be NA
        log.info("human rater %s: %d scored items", name, len(humans[name]))

    pd.concat({n: h for n, h in humans.items()}, names=["rater", "id"]).to_csv(out / "human_scores.csv")
    rows = []
    others = {**judges, **{f"human_{n}": h for n, h in humans.items()}}
    for name, h in humans.items():
        for other, o in others.items():
            if other == f"human_{name}":
                continue
            for c in CRITERIA:
                pair = np.column_stack([h[c], o[c].reindex(h.index)])
                pair = pair[~np.isnan(pair).any(1)]
                if len(pair) < 2:
                    continue
                rows.append(pair_row(name, other, c, pair, rng))
    items = sorted(set().union(*(h.index for h in humans.values())))
    for (a, ja), (b, jb) in itertools.combinations(judges.items(), 2):
        for c in CRITERIA:
            pair = np.column_stack([ja[c].reindex(items), jb[c].reindex(items)])
            pair = pair[~np.isnan(pair).any(1)]
            if len(pair) >= 2:
                rows.append(pair_row(a, b, c, pair, rng))
    pd.DataFrame(rows).to_csv(out / "human_agreement.csv", index=False)

    rows = []
    for name, h in humans.items():
        df = h.join(key["source"])
        for other in ("justify", "base_cot"):
            for c in CRITERIA:
                x = df.loc[df["source"] == "pr2f", c].dropna().to_numpy()
                y = df.loc[df["source"] == other, c].dropna().to_numpy()
                s = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(N_BOOT)]
                rows.append({"rater": name, "over": other, "criterion": c,
                             "lead": round(float(x.mean() - y.mean()), 3),
                             "ci": f"[{np.percentile(s, 2.5):.2f}, {np.percentile(s, 97.5):.2f}]"})
    pd.DataFrame(rows).to_csv(out / "human_leads.csv", index=False)

    rows = []
    for name, h in humans.items():
        df = h.join(key["source"])
        for src in SOURCES:
            sub = df[df["source"] == src]
            rows.append({"rater": name, "source": src, "n": len(sub),
                         **{c: round(float(sub[c].mean()), 3) for c in CRITERIA}})
    pd.DataFrame(rows).to_csv(out / "human_scores_by_source.csv", index=False)
    with pd.option_context("display.width", 200):
        log.info("human vs judges:\n%s", pd.DataFrame(pd.read_csv(out / "human_agreement.csv"))
                 .pivot_table(index=["rater", "against"], columns="criterion", values="qwk"))


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "results" / "rq3"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    key = pd.concat([pd.read_csv(f) for f in KEYS]).set_index("id")
    scores = {j: load_scores(f) for j, f in JUDGES.items()}
    main_ids = key.index
    first = {j: s[~s.index.str.endswith("#2")].reindex(main_ids) for j, s in scores.items()}
    assert all(f.notna().any(axis=1).all() for f in first.values()), "a judge is missing items"

    merged = key.copy()
    for j, f in first.items():
        merged = merged.join(f.add_suffix(f"_{j}"))
    merged.to_csv(out / "judges_merged.csv")
    median = pd.DataFrame({c: np.nanmedian(np.stack([first[j][c].to_numpy() for j in first]), axis=0)
                           for c in CRITERIA}, index=main_ids).join(key["source"])
    median.to_csv(out / "judges_median3.csv")

    rows = []
    for c in CRITERIA:
        row = {"criterion": c}
        for a, b in itertools.combinations(first, 2):
            pair = np.column_stack([first[a][c], first[b][c]])
            pair = pair[~np.isnan(pair).any(1)]
            row[f"qwk_{a}_{b}"] = qwk(pair[:, 0], pair[:, 1])
            lo, hi = boot_ci(pair, lambda p: qwk(p[:, 0], p[:, 1]), rng)
            row[f"qwk_{a}_{b}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
            row[f"exact_{a}_{b}"] = float((pair[:, 0] == pair[:, 1]).mean())
            row[f"alpha_{a}_{b}"] = ordinal_alpha(pair.astype(float))
        row["alpha_3"] = ordinal_alpha(np.column_stack([first[j][c] for j in first]))
        rows.append(row)
    agreement = pd.DataFrame(rows).set_index("criterion")
    agreement.round(3).to_csv(out / "agreement.csv")

    rows = []
    for j, s in scores.items():
        rep = s[s.index.str.endswith("#2")]
        if rep.empty:
            continue
        orig = s.reindex(rep.index.str[:-2])
        for c in CRITERIA:
            pair = np.column_stack([orig[c].to_numpy(), rep[c].to_numpy()])
            pair = pair[~np.isnan(pair).any(1)]
            rows.append({"judge": j, "criterion": c, "n": len(pair), "qwk": qwk(pair[:, 0], pair[:, 1]),
                         "identical": float((pair[:, 0] == pair[:, 1]).mean())})
    pd.DataFrame(rows).round(3).to_csv(out / "self_consistency.csv", index=False)

    rows = []
    for j, f in {**first, "median": median[list(CRITERIA)]}.items():
        df = f.join(key["source"])
        for src in SOURCES:
            sub = df[df["source"] == src]
            row = {"judge": j, "source": src, "n": len(sub)}
            for c in CRITERIA:
                v = sub[c].dropna().to_numpy()
                lo, hi = boot_ci(v, np.mean, rng)
                row[c] = round(float(v.mean()), 3)
                row[f"{c}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
            rows.append(row)
    by_source = pd.DataFrame(rows)
    by_source.to_csv(out / "scores_by_source.csv", index=False)

    rows = []
    for j in [*first, "median"]:
        m = by_source[by_source["judge"] == j].set_index("source")
        for other in ("justify", "base_cot"):
            rows.append({"judge": j, "over": other,
                         **{c: round(float(m.loc["pr2f", c] - m.loc[other, c]), 3) for c in CRITERIA}})
    pd.DataFrame(rows).to_csv(out / "leads.csv", index=False)

    human_agreement(key, first, rng, out)

    with pd.option_context("display.width", 200, "display.max_columns", 40):
        log.info("agreement:\n%s", agreement[[c for c in agreement if not c.endswith("_ci")]].round(2))
        log.info("self-consistency:\n%s", pd.read_csv(out / "self_consistency.csv"))
        log.info("median of judges by source:\n%s",
                 by_source[by_source.judge == "median"].set_index("source")[list(CRITERIA)])
        log.info("leads of the reasoning student:\n%s", pd.read_csv(out / "leads.csv"))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
