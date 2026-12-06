#!/usr/bin/env python3
"""Generate CoT rationales with the Claude API for a 20% stratified slice of the distillation
corpus (buckets: high-stakes decisive 40%, gentle decisive 35%, all-IDLE 25%).
Writes cot_labels_<stem>.jsonl keyed on (t, slice).

Usage (project root, anthropic installed):
    python scripts/gen_cot_labels.py plan            # sampling plan, no API calls
    python scripts/gen_cot_labels.py preview --n 12  # a few synchronous samples
    python scripts/gen_cot_labels.py submit          # Batches API job
    python scripts/gen_cot_labels.py collect         # poll and write the labels

This prompt and sampler wrote ``cot_labels_sac_merlin_distill_20260630_125224.jsonl``
(Claude Opus 4.8, Batches API, 3,504 labels); they join onto the corpus of record
(``sac_merlin_distill_20260707_002108.jsonl``) by ``(t, slice)``.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anthropic

# ── Project imports (single source of truth for the action codec) ────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.agent import ACTION_VOCAB, IDLE_IDX  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("gen_cot")

# ── Config ───────────────────────────────────────────────────────────────────
MODEL = "claude-opus-4-8"
DATASET_DIR = PROJECT_ROOT / "notebooks" / "artifacts" / "sft_datasets"

COT_FRACTION = 0.20          # share of all rows that get a CoT
BUCKET_FRACTIONS = {         # split of the CoT budget across buckets (sum→1.0)
    "high_decisive":  0.40,
    "gentle_decisive": 0.35,
    "idle":           0.25,
}
SEED = 42
MAX_WORDS = 25               # the deployed [Output] cap ("under 25 words")
MAX_TOKENS = 120
EFFORT = "low"               # reasoning effort

_BLD_RE = re.compile(
    r"B(\d+):\s*SoC=\s*([\d.]+)%\s*load=([\d.]+)\s*kWh\s*solar=([\d.]+)\s*kWh"
)
_HEAD_RE = re.compile(r"^([A-Za-z]+),\s*([A-Za-z]+)\s*([\d:]+)\s*\|\s*price=(\w+)\s*\|\s*carbon=(\w+)")
_ACTION_RE = re.compile(r"<action building=(\d+)>([A-Z_0-9]+)</action>")


# ── Parsing ────────────────────────────────────────────────────────────────
def parse_row(r: dict) -> dict:
    """Extract the human-readable facts + stakes from one JSONL row."""
    prompt = r["prompt"]
    lines = prompt.split("\n")
    header = next((ln.strip() for ln in lines if "price=" in ln), "")
    m = _HEAD_RE.match(header)
    head = {
        "month": m.group(1), "weekday": m.group(2), "hour": m.group(3),
        "price": m.group(4), "carbon": m.group(5),
    } if m else {}

    blds = []
    for ln in lines:
        bm = _BLD_RE.search(ln)
        if bm:
            blds.append({
                "soc": float(bm.group(2)),
                "load": float(bm.group(3)),
                "solar": float(bm.group(4)),
            })
    toks = [t for _, t in _ACTION_RE.findall(r["response"])]

    return {
        "t": r["t"],
        "slice": r["slice"],
        "header": header,
        "head": head,
        "buildings": blds,
        "tokens": toks,
        "q": r.get("q"),
    }


def row_stakes(parsed: dict) -> float:
    """Per-row stakes ∈ [0, 1]: max over buildings of the best action's Q margin over IDLE."""
    q = parsed["q"]
    if q:
        best = 0.0
        for qb in q:
            idle_q = qb[IDLE_IDX]
            span = max(qb) - min(qb)
            if span <= 1e-9:
                continue
            best = max(best, (max(qb) - idle_q) / span)
        return best
    # no-q fallback: ordinal distance of the chosen token from IDLE
    dists = [abs(ACTION_VOCAB.index(t) - IDLE_IDX) for t in parsed["tokens"]
             if t in ACTION_VOCAB]
    return (max(dists) / IDLE_IDX) if dists else 0.0


def is_idle_row(parsed: dict) -> bool:
    """True when every building of a parsed row is IDLE."""
    return all(t == "IDLE" for t in parsed["tokens"])


def key_of(parsed: dict) -> str:
    """Stable, unique custom_id for a row: t + concatenated global slice ids."""
    return f"t{parsed['t']}_s{''.join(str(i) for i in parsed['slice'])}"


# ── Stratified sampling ──────────────────────────────────────────────────────
def build_plan(rows: list[dict]) -> dict:
    """Classify rows, compute stakes, and seeded-sample the 20% per bucket."""
    parsed = [parse_row(r) for r in rows]
    for p in parsed:
        p["stakes"] = row_stakes(p)
        p["is_idle"] = is_idle_row(p)

    idle_pool = [p for p in parsed if p["is_idle"]]
    decisive = [p for p in parsed if not p["is_idle"]]
    decisive.sort(key=lambda p: p["stakes"], reverse=True)
    half = len(decisive) // 2
    high_band, gentle_band = decisive[:half], decisive[half:]

    n_total = len(parsed)
    n_cot = round(COT_FRACTION * n_total)
    targets = {k: round(v * n_cot) for k, v in BUCKET_FRACTIONS.items()}

    rng = random.Random(SEED)

    def take(pool: list[dict], n: int) -> tuple[list[dict], int]:
        """Seeded-sample min(n, len(pool)) rows; return (sample, shortfall)."""
        if n >= len(pool):
            return list(pool), n - len(pool)
        return rng.sample(pool, n), 0

    idle_sel, _ = take(idle_pool, targets["idle"])
    high_sel, high_short = take(high_band, targets["high_decisive"])
    gentle_target = targets["gentle_decisive"] + high_short
    gentle_sel, gentle_short = take(gentle_band, gentle_target)
    if gentle_short:
        remaining = [p for p in high_band if p not in high_sel]
        extra, _ = take(remaining, gentle_short)
        high_sel += extra

    chosen = (
        [("high_decisive", p) for p in high_sel]
        + [("gentle_decisive", p) for p in gentle_sel]
        + [("idle", p) for p in idle_sel]
    )

    plan_rows = [{
        "key": key_of(p), "t": p["t"], "slice": p["slice"],
        "bucket": bucket, "stakes": round(p["stakes"], 4),
        "month": p["head"].get("month"), "hour": p["head"].get("hour"),
    } for bucket, p in chosen]

    return {
        "config": {
            "model": MODEL, "seed": SEED, "cot_fraction": COT_FRACTION,
            "bucket_fractions": BUCKET_FRACTIONS, "max_words": MAX_WORDS,
        },
        "n_total_rows": n_total,
        "n_cot": len(plan_rows),
        "pool_sizes": {"idle": len(idle_pool), "decisive": len(decisive)},
        "rows": plan_rows,
    }


def print_plan_summary(plan: dict) -> None:
    """Log how the planned slice is stratified (counts per stratum)."""
    from collections import Counter
    rows = plan["rows"]
    log.info("\n=== CoT plan ===")
    log.info(f"total rows: {plan['n_total_rows']}   CoT rows: {plan['n_cot']} "
             f"({100 * plan['n_cot'] / plan['n_total_rows']:.1f}%)")
    log.info(f"pools: idle={plan['pool_sizes']['idle']}  "
             f"decisive={plan['pool_sizes']['decisive']}")
    bc = Counter(r["bucket"] for r in rows)
    for b in BUCKET_FRACTIONS:
        st = [r["stakes"] for r in rows if r["bucket"] == b]
        rng = f"stakes {min(st):.2f}–{max(st):.2f}" if st else "—"
        log.info(f"  {b:16s} {bc[b]:5d}   {rng}")
    mc = Counter(r["month"] for r in rows)
    log.info("  month coverage: " + "  ".join(
        f"{m}:{mc[m]}" for m in sorted(mc, key=lambda x: list(mc).index(x))))


# ── Prompt construction ──────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are labelling a dataset that teaches a small battery-control policy to explain its own actions. \
Each hour you are given the state of several buildings that share one grid connection, and the control \
action an expert controller took for each building's battery. Write a SHORT first-person rationale — the \
controller's own reasoning — that explains why those actions make sense for that hour.

How the system works (the policy is taught this same model):
- Each building runs on its own solar first, buys the shortfall from the grid, and exports any solar beyond its load for almost nothing.
- While solar is above the load, the spare solar is worth more stored than exported, so a gentle CHARGE captures the surplus — until the battery is nearly full.
- While solar is below the load, charging only pulls from the grid; the battery is usually better kept in reserve and DISCHARGED sparingly to cover the load when grid power is expensive (PEAK price / high carbon).
- When grid power is cheap and clean (LOW price, LOW carbon) and a battery is low, a gentle CHARGE can stock up reserve for a later expensive hour, even with no solar.
- A small action already captures most of a typical surplus or deficit; charging several buildings hard at once spikes the shared demand.
- A full battery cannot store more and an empty one has nothing to give, so it IDLEs.

Rules for the rationale:
- Aim for about 18 words; never more than 24. One or two short sentences. Present tense, first person ("I ...").
- Explain the ACTIONS YOU ARE GIVEN — do not propose different ones, do not second-guess them, never use the word "expert".
- Ground it in the actual numbers: surplus (solar − load), state of charge, and the price/carbon band when they matter.
- If an action does not fit the simple pattern (e.g. charging overnight with no solar), explain it from price, carbon, or building up reserve for later.
- When the buildings differ, note the contrast briefly (why one charges more, or why one idles).
- Plain prose only. No bullet points, no headings, no quotation marks, no <thought> tags. Output ONLY the rationale text and nothing else.

Examples (each is about 20 words):

[State] Jan, Fri 09:00 | price=LOW | carbon=HIGH
B0: SoC=11% load=0.85kWh solar=2.57kWh -> CHARGE_30
B1: SoC=37% load=0.69kWh solar=1.16kWh -> CHARGE_10
B2: SoC=3% load=0.78kWh solar=1.24kWh -> CHARGE_20
Rationale: Solar exceeds load everywhere, so I store the surplus instead of exporting it cheaply — B0 has the most spare power, so it charges hardest.

[State] Jul, Fri 16:00 | price=PEAK | carbon=HIGH
B0: SoC=99% load=2.78kWh solar=2.12kWh -> DISCHARGE_10
B1: SoC=83% load=2.99kWh solar=0.62kWh -> DISCHARGE_30
B2: SoC=95% load=1.50kWh solar=0.67kWh -> DISCHARGE_10
Rationale: Peak price and solar now under load, so I cover the shortfall from the full batteries; B1's deficit is largest, so it discharges most.

[State] Jun, Sun 02:00 | price=LOW | carbon=LOW
B0: SoC=22% load=0.51kWh solar=0.00kWh -> IDLE
B1: SoC=11% load=3.67kWh solar=0.00kWh -> IDLE
B2: SoC=17% load=0.59kWh solar=0.00kWh -> IDLE
Rationale: No solar and cheap, clean grid power overnight with low reserves; nothing worth storing and little worth spending, so I hold all three batteries."""


def build_user_message(parsed: dict) -> str:
    """The per-row facts block the model rationalises."""
    h = parsed["head"]
    lines = [f"[State] {h.get('month')}, {h.get('weekday')} {h.get('hour')} "
             f"| price={h.get('price')} | carbon={h.get('carbon')}"]
    for i, (b, tok) in enumerate(zip(parsed["buildings"], parsed["tokens"])):
        # No precomputed surplus, as in render_state.
        lines.append(f"B{i}: SoC={b['soc']:.0f}% load={b['load']:.2f}kWh "
                     f"solar={b['solar']:.2f}kWh -> {tok}")
    lines.append("\nWrite the rationale (under 25 words, first person, "
                 "explaining these actions).")
    return "\n".join(lines)


def _system_blocks() -> list[dict]:
    """System prompt as a single cached block."""
    return [{"type": "text", "text": SYSTEM_PROMPT,
             "cache_control": {"type": "ephemeral"}}]


def _make_params(parsed: dict) -> dict:
    p = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": _system_blocks(),
        "messages": [{"role": "user", "content": build_user_message(parsed)}],
    }
    if EFFORT:
        p["output_config"] = {"effort": EFFORT}
    return p


def n_words(s: str) -> int:
    """Number of whitespace-separated words."""
    return len(s.split())


# ── IO helpers ───────────────────────────────────────────────────────────────
def latest_dataset() -> Path:
    """The newest distillation JSONL in the dataset folder (pass --input to choose another)."""
    files = sorted(DATASET_DIR.glob("sac_merlin_distill_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No SAC distill JSONL in {DATASET_DIR}")
    return files[-1]


def load_rows(path: Path) -> list[dict]:
    """Read a JSONL file into a list of rows."""
    return [json.loads(ln) for ln in path.open()]


def plan_path(input_path: Path) -> Path:
    """Where the label plan for an input corpus is stored."""
    return DATASET_DIR / f"cot_plan_{input_path.stem}.json"


def labels_path(input_path: Path) -> Path:
    """Where the collected labels for an input corpus are written."""
    return DATASET_DIR / f"cot_labels_{input_path.stem}.jsonl"


def batch_id_path(input_path: Path) -> Path:
    """Where the submitted batch id for an input corpus is stored."""
    return DATASET_DIR / f"cot_batch_{input_path.stem}.txt"


def get_client() -> "anthropic.Anthropic":
    """An Anthropic client, with the key read from the project .env."""
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    import anthropic
    return anthropic.Anthropic()


def parsed_by_key(rows: list[dict]) -> dict[str, dict]:
    """Parse every row and index it by its (t, slice) key."""
    out = {}
    for r in rows:
        p = parse_row(r)
        out[key_of(p)] = p
    return out


# ── Subcommands ──────────────────────────────────────────────────────────────
def cmd_plan(args: argparse.Namespace) -> None:
    """Build and save the stratified label plan."""
    inp = Path(args.input) if args.input else latest_dataset()
    log.info(f"input: {inp.name}")
    plan = build_plan(load_rows(inp))
    pp = plan_path(inp)
    pp.write_text(json.dumps(plan, indent=2))
    print_plan_summary(plan)
    log.info(f"\nplan written: {pp}")


def _extract_text(resp: "anthropic.types.Message") -> str:
    """The text of a model response, without surrounding quotes."""
    txt = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return txt.strip().strip('"').strip()


def cmd_preview(args: argparse.Namespace) -> None:
    """Print a few rendered label requests and their generated rationales."""
    inp = Path(args.input) if args.input else latest_dataset()
    pp = plan_path(inp)
    plan = json.loads(pp.read_text()) if pp.exists() else build_plan(load_rows(inp))
    by_key = parsed_by_key(load_rows(inp))
    client = get_client()

    rng = random.Random(SEED)
    rows = plan["rows"]
    by_bucket: dict[str, list] = {}
    for r in rows:
        by_bucket.setdefault(r["bucket"], []).append(r)
    picks = []
    per = max(1, args.n // max(1, len(by_bucket)))
    for b, rs in by_bucket.items():
        picks += rng.sample(rs, min(per, len(rs)))
    picks = picks[: args.n]

    log.info(f"\n=== preview ({len(picks)} rationales, {MODEL}) ===")
    for r in picks:
        p = by_key[r["key"]]
        resp = client.messages.create(**_make_params(p))
        cot = _extract_text(resp)
        log.info("\n" + build_user_message(p).split("\nWrite the rationale")[0])
        flag = "" if n_words(cot) <= MAX_WORDS else f"  ⚠ {n_words(cot)} words"
        log.info(f"  [{r['bucket']} stakes={r['stakes']}] -> {cot}{flag}")


def cmd_submit(args: argparse.Namespace) -> None:
    """Submit the planned requests as one Batches API job."""
    inp = Path(args.input) if args.input else latest_dataset()
    pp = plan_path(inp)
    if not pp.exists():
        plan = build_plan(load_rows(inp))
        pp.write_text(json.dumps(plan, indent=2))
        log.info(f"(plan did not exist — built {pp})")
    else:
        plan = json.loads(pp.read_text())
    by_key = parsed_by_key(load_rows(inp))
    client = get_client()

    requests = [
        {"custom_id": r["key"], "params": _make_params(by_key[r["key"]])}
        for r in plan["rows"]
    ]
    log.info(f"submitting {len(requests)} requests to the Batches API ({MODEL})…")
    batch = client.messages.batches.create(requests=requests)
    batch_id_path(inp).write_text(batch.id)
    log.info(f"batch id: {batch.id}  (saved to {batch_id_path(inp).name})")
    log.info(f"status: {batch.processing_status} — run `collect` to poll + write labels")


def cmd_collect(args: argparse.Namespace) -> None:
    """Download a finished batch and write the validated labels."""
    inp = Path(args.input) if args.input else latest_dataset()
    bid = args.batch_id or batch_id_path(inp).read_text().strip()
    client = get_client()

    while True:
        batch = client.messages.batches.retrieve(bid)
        c = batch.request_counts
        log.info(f"status={batch.processing_status}  "
                 f"done={c.succeeded} err={c.errored} processing={c.processing}")
        if batch.processing_status == "ended":
            break
        time.sleep(args.poll)

    out, n_over, n_err = [], 0, 0
    plan = json.loads(plan_path(inp).read_text())
    bucket_of = {r["key"]: (r["bucket"], r["slice"], r["t"]) for r in plan["rows"]}
    for res in client.messages.batches.results(bid):
        if res.result.type != "succeeded":
            n_err += 1
            continue
        cot = _extract_text(res.result.message)
        bucket, sl, t = bucket_of[res.custom_id]
        w = n_words(cot)
        n_over += w > MAX_WORDS
        out.append({"t": t, "slice": sl, "key": res.custom_id,
                    "bucket": bucket, "cot": cot, "n_words": w})

    out.sort(key=lambda r: (r["t"], r["slice"]))
    lp = labels_path(inp)
    with lp.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    log.info(f"\nwrote {len(out)} labels -> {lp}")
    log.info(f"errors: {n_err}   over {MAX_WORDS} words: {n_over} "
             f"({100 * n_over / max(1, len(out)):.1f}%)")


def main() -> None:
    """CLI entry point: plan / preview / submit / collect."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "preview", "submit", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--input", help="SAC distill JSONL (default: latest)")
        if name == "preview":
            s.add_argument("--n", type=int, default=12)
        if name == "collect":
            s.add_argument("--batch-id", dest="batch_id", default=None)
            s.add_argument("--poll", type=int, default=30, help="poll seconds")
    args = ap.parse_args()
    {"plan": cmd_plan, "preview": cmd_preview,
     "submit": cmd_submit, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
