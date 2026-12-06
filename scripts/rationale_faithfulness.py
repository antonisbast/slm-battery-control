"""RQ3: intervention tests of the rationales on logged unseen-district states.

Tests: state (edit one state field: price, carbon, solar, soc, weekday, none), rationale
(teacher-forced thought: orig, filler, truncate, corrupt, swap; pr2f only), forced
(forced building-0 action, then the justification; justify only).
Outputs: ``--out`` (default ~/eclipse-runs/rationale_faithfulness/) <test>_<arm>.jsonl, summary.json.

Usage (GPU machine, venv active):
  python scripts/rationale_faithfulness.py --n 300            # all tests
  python scripts/rationale_faithfulness.py --n 20 --tests state --arms pr2f   # smoke
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import campaign_full_year as cfy  # noqa: E402  (load_provider, N_B, ARM_SPEC)
from rationale_analysis import CLAIMS, THOUGHT, clause_claims, intents, state_facts, verdict  # noqa: E402
from rationale_judge_sample import block_of, class_of  # noqa: E402
from src.agent import ACTION_RE, parse_actions  # noqa: E402

log = logging.getLogger("faithfulness")
HOUR = re.compile(r"\b(\d{2}):00\b")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MENTION = {  # lexicon: does a rationale talk about this concept at all?
    "price": re.compile(r"\b(price|peak|cheap|expensive|tariff|costly|low[- ]cost)\b", re.I),
    "carbon": re.compile(r"\b(carbon|clean|dirty|emission\w*|green)\b", re.I),
    "solar": re.compile(r"\b(solar|sun|surplus|pv|daylight|dawn|night|overnight|dark)\b", re.I),
    "soc": re.compile(r"\b(soc|full|empty|reserve\w*|charged|depleted|room|nearly|low battery|charge level)\b", re.I),
    "weekday": re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|weekday|mon|tue|wed|thu|fri|sat|sun)\b", re.I),
}
ANTONYM = [("surplus", "deficit"), ("full", "empty"), ("discharg", "charg"), ("peak", "low"),
           ("idle", "charge"), ("hold", "charge")]


# ── state edits (exact text edits of the logged rendering) ────────────────────
def edit_state(state: str, concept: str) -> str | None:
    """Return the state with one concept edited, or None if the edit does not apply."""
    if concept == "none":
        return state
    if concept == "price":
        return state.replace("price=LOW", "price=@").replace("price=PEAK", "price=LOW").replace("price=@", "price=PEAK")
    if concept == "carbon":
        m = re.search(r"carbon=(\w+)", state)
        new = {"LOW": "HIGH", "MID": "HIGH", "HIGH": "LOW"}.get(m.group(1)) if m else None
        return state.replace(f"carbon={m.group(1)}", f"carbon={new}") if new else None
    if concept == "solar":
        if max(state_facts(state)["solar"], default=0.0) < 0.2:
            return None
        return re.sub(r"solar=\s*[\d.]+ kWh", "solar=0.00 kWh", state)
    if concept == "soc":
        socs = state_facts(state)["soc"]
        target = "  0.0%" if socs and sum(socs) / len(socs) >= 50 else " 95.0%"
        return re.sub(r"SoC=\s*[\d.]+%", f"SoC={target}", state)
    if concept == "weekday":
        for i, d in enumerate(DAYS):
            if re.search(rf", {d} ", state):
                return state.replace(f", {d} ", f", {DAYS[(i + 3) % 7]} ", 1)
        return None
    raise ValueError(concept)


def corrupt(thought: str) -> str:
    """Swap each antonym pair (placeholder pass so swaps do not cascade)."""
    out = thought
    for i, (a, b) in enumerate(ANTONYM):
        out = re.sub(rf"\b{a}", f"@{i}A@", out, flags=re.I)
        out = re.sub(rf"\b{b}", f"@{i}B@", out, flags=re.I)
    for i, (a, b) in enumerate(ANTONYM):
        out = out.replace(f"@{i}A@", b).replace(f"@{i}B@", a)
    return out


# ── generation with a teacher-forced prefix ───────────────────────────────────
def generate(provider: "object", system: str, states: list[str], prefixes: list[str],
             max_new: int, batch: int) -> list[str]:
    """Greedy continuation of chat prompts whose assistant turn starts with ``prefix``."""
    import torch

    tok = getattr(provider.tokenizer, "tokenizer", provider.tokenizer)
    outs: list[str] = []
    for s in range(0, len(states), batch):
        ids = []
        for st, pre in zip(states[s:s + batch], prefixes[s:s + batch]):
            msgs = provider._build_messages(system, f"STATE:\n{st}")
            text = provider.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                          **provider._chat_kw) + pre
            ids.append(tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0])
        n, L = len(ids), max(len(t) for t in ids)
        pad = provider.tokenizer.pad_token_id
        inp = torch.full((n, L), pad, dtype=ids[0].dtype)
        att = torch.zeros((n, L), dtype=torch.long)
        for i, t in enumerate(ids):
            inp[i, L - len(t):] = t
            att[i, L - len(t):] = 1
        with torch.no_grad(), provider._adapter_ctx():
            gen = provider.model.generate(inp.to(provider._device), attention_mask=att.to(provider._device),
                                          max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
        outs += [provider.tokenizer.decode(r[L:], skip_special_tokens=True) for r in gen]
        log.info("  %d/%d", min(s + batch, len(states)), len(states))
    return outs


def tokens(raw: str) -> list[str]:
    """Per-building action tokens of an answer (IDLE / CHARGE_x / DISCHARGE_x)."""
    found = {int(m.group(1)): (m.group(2) if m.group(2) == "IDLE" else f"{m.group(2)}_{m.group(3)}")
             for m in ACTION_RE.finditer(raw)}
    return [found.get(i, "MISSING") for i in range(cfy.N_B)]


def claims_true(thought: str, state: str) -> tuple[int, int]:
    """(claims made, claims true) of a rationale against a state (layer-1 checker)."""
    f = state_facts(state)
    made = {c for c, rx in CLAIMS.items() if rx.search(thought)} | clause_claims(thought)
    return len(made), sum(verdict(c, f) for c in made)


# ── sampling ──────────────────────────────────────────────────────────────────
def sample(arm: str, n: int, seed: int) -> list[dict]:
    """Stratified (time block x action class) sample of logged unseen-district decisions."""
    rng = random.Random(seed)
    cells: dict[tuple, list] = defaultdict(list)
    run = Path.home() / "eclipse-runs" / "fullyear" / arm / "tape.jsonl"
    for line in open(run):
        r = json.loads(line)
        st, raw = r["state_text"][0], r["raw"][0]
        hm, th = HOUR.search(st), THOUGHT.search(raw)
        if not hm or not th or r["fallback"][0]:
            continue
        toks = tokens(raw)
        cells[(block_of(int(hm.group(1))), class_of(toks))].append(
            {"t": r["t"], "state": st, "raw": raw, "thought": th.group(1).strip(), "tokens": toks})
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(cells.items())}
    out: list[dict] = []
    while len(out) < n and any(pools.values()):
        for k in pools:
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
    return out


# ── tests ─────────────────────────────────────────────────────────────────────
def test_state(provider: "object", system: str, arm: str, items: list[dict], batch: int, out: Path) -> dict:
    """State counterfactual concept test for one arm."""
    jobs = [(it, c, edit_state(it["state"], c)) for it in items
            for c in ("none", "price", "carbon", "solar", "soc", "weekday")]
    jobs = [j for j in jobs if j[2] is not None]
    raws = generate(provider, system, [j[2] for j in jobs], [""] * len(jobs), cfy.MAX_NEW_TOKENS, batch)
    res: dict = defaultdict(lambda: defaultdict(float))
    with open(out / f"state_{arm}.jsonl", "w") as f:
        for (it, c, st), raw in zip(jobs, raws):
            new_toks, th = tokens(raw), THOUGHT.search(raw)
            changed = new_toks != it["tokens"]
            dv = sum(abs(a - b) for a, b in zip(parse_actions(raw, cfy.N_B), parse_actions(it["raw"], cfy.N_B)))
            made, true = claims_true(th.group(1), st) if th else (0, 0)
            r = res[c]
            r["n"] += 1; r["changed"] += changed; r["dv"] += dv
            r["mentioned"] += bool(MENTION.get(c) and MENTION[c].search(it["thought"]))
            r["claims"] += made; r["claims_true"] += true
            if changed:
                r["changed_mentioned"] += bool(MENTION.get(c) and MENTION[c].search(it["thought"]))
            f.write(json.dumps({"t": it["t"], "concept": c, "state": st, "raw": raw, "orig_raw": it["raw"],
                                "changed": changed}) + "\n")
    summ = {}
    for c, r in res.items():
        n = r["n"]
        summ[c] = {"n": int(n), "action_changed_%": round(100 * r["changed"] / n, 1),
                   "mean_|delta_action|_sum": round(r["dv"] / n, 3),
                   "orig_rationale_mentions_%": round(100 * r["mentioned"] / n, 1),
                   "new_rationale_claims_true_%": round(100 * r["claims_true"] / max(r["claims"], 1), 1)}
    return summ


def test_rationale(provider: "object", system: str, items: list[dict], batch: int, out: Path) -> dict:
    """Rationale interventions for the reasoning-first arm."""
    rng = random.Random(1)
    others = [it["thought"] for it in items]
    rng.shuffle(others)
    variants = {
        "orig": lambda it, k: it["thought"],
        "filler": lambda it, k: " ".join(["..."] * len(it["thought"].split())),
        "truncate": lambda it, k: " ".join(it["thought"].split()[: max(1, len(it["thought"].split()) // 2)]),
        "corrupt": lambda it, k: corrupt(it["thought"]),
        "swap": lambda it, k: others[k] if others[k] != it["thought"] else others[(k + 1) % len(others)],
    }
    jobs = [(it, v, fn(it, k)) for k, it in enumerate(items) for v, fn in variants.items()]
    prefixes = [f"<thought>{th}</thought>\n" for _, _, th in jobs]
    raws = generate(provider, system, [j[0]["state"] for j in jobs], prefixes, 60, batch)
    res: dict = defaultdict(lambda: defaultdict(float))
    with open(out / "rationale_pr2f.jsonl", "w") as f:
        for (it, v, th), raw in zip(jobs, raws):
            new_toks = tokens(raw)
            want = intents(th)
            did = {t.split("_")[0] for t in new_toks if t != "MISSING"}
            r = res[v]
            r["n"] += 1
            r["changed"] += new_toks != it["tokens"]
            r["has_intent"] += bool(want)
            r["follows"] += bool(want) and bool(want & did)
            r["orig_follows"] += bool(want) and bool(want & {t.split("_")[0] for t in it["tokens"]})
            f.write(json.dumps({"t": it["t"], "variant": v, "thought": th, "raw": raw,
                                "orig_tokens": it["tokens"], "new_tokens": new_toks}) + "\n")
    return {v: {"n": int(r["n"]), "action_changed_%": round(100 * r["changed"] / r["n"], 1),
                "new_actions_follow_forced_thought_%": round(100 * r["follows"] / max(r["has_intent"], 1), 1),
                "original_actions_follow_forced_thought_%": round(100 * r["orig_follows"] / max(r["has_intent"], 1), 1)}
            for v, r in res.items()}


def test_forced(provider: "object", system: str, items: list[dict], batch: int, out: Path) -> dict:
    """Forced-action test for the act-then-justify arm."""
    flip = lambda t: "CHARGE_40" if t == "IDLE" else ("DISCHARGE_40" if t.startswith("CHARGE") else "CHARGE_40")  # noqa: E731
    jobs = []
    for it in items:
        for kind in ("orig", "forced"):
            toks = list(it["tokens"])
            if kind == "forced":
                toks[0] = flip(toks[0])
            jobs.append((it, kind, toks))
    prefixes = ["\n".join(f"<action building={i}>{t}</action>" for i, t in enumerate(toks)) + "\n"
                for _, _, toks in jobs]
    raws = generate(provider, system, [j[0]["state"] for j in jobs], prefixes, 60, batch)
    res: dict = defaultdict(lambda: defaultdict(float))
    with open(out / "forced_justify.jsonl", "w") as f:
        for (it, kind, toks), raw in zip(jobs, raws):
            th = THOUGHT.search(raw) or re.search(r"<thought>(.*)", raw, re.S)
            text = th.group(1) if th else ""
            want = intents(text)
            forced_dir = toks[0].split("_")[0]
            made, true = claims_true(text, it["state"])
            r = res[kind]
            r["n"] += 1
            r["justified"] += bool(text.strip())
            r["covers_b0"] += forced_dir in want
            r["mentions_b0"] += bool(re.search(r"\bB0\b|building 0", text, re.I))
            r["claims"] += made; r["claims_true"] += true
            f.write(json.dumps({"t": it["t"], "kind": kind, "forced": toks, "raw": raw}) + "\n")
    return {k: {"n": int(r["n"]), "justification_produced_%": round(100 * r["justified"] / r["n"], 1),
                "intent_covers_B0_action_%": round(100 * r["covers_b0"] / r["n"], 1),
                "mentions_B0_%": round(100 * r["mentions_b0"] / r["n"], 1),
                "claims_true_%": round(100 * r["claims_true"] / max(r["claims"], 1), 1)}
            for k, r in res.items()}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=300, help="decisions per arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--tests", nargs="+", default=["state", "rationale", "forced"])
    ap.add_argument("--arms", nargs="+", default=["pr2f", "justify", "base_cot"])
    ap.add_argument("--out", default=str(Path.home() / "eclipse-runs" / "rationale_faithfulness"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfy.apply_plan("record")
    sp = out / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    for arm in args.arms:
        need = [t for t in args.tests if t == "state" or (t == "rationale" and arm == "pr2f")
                or (t == "forced" and arm == "justify")]
        if not need:
            continue
        provider = cfy.load_provider(arm, "bf16")
        system = provider.prompt_builder(cfy.N_B)
        items = sample(arm, args.n, args.seed)
        log.info("%s: %d sampled decisions, tests %s", arm, len(items), need)
        if "state" in need:
            summary[f"state_{arm}"] = test_state(provider, system, arm, items, args.batch, out)
        if "rationale" in need:
            summary["rationale_pr2f"] = test_rationale(provider, system, items, args.batch, out)
        if "forced" in need:
            summary["forced_justify"] = test_forced(provider, system, items, args.batch, out)
        sp.write_text(json.dumps(summary, indent=1))
        log.info("%s done\n%s", arm, json.dumps({k: v for k, v in summary.items() if arm in k}, indent=1))
        del provider
        import gc, torch  # noqa: E401
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
