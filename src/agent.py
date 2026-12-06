"""LLM-as-policy: text state renderer, action codec and parser, system prompt, policy adapters."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:  # type hints only; src.providers imports this module
    from src.providers import LocalHFProvider


# ── Thresholds ────────────────────────────────────────────────────────────────
PRICE_PEAK_THRESHOLD: float = 0.30

CARBON_MID_THRESHOLD:  float = 0.14  # LOW | MID  edge
CARBON_HIGH_THRESHOLD: float = 0.17  # MID | HIGH edge


def price_bucket(v: float | None) -> str:
    """Price label of the text state: PEAK at or above the threshold, LOW below, ? if unknown."""
    if v is None:
        return "?"
    return "PEAK" if v >= PRICE_PEAK_THRESHOLD else "LOW"


def carbon_bucket(v: float | None) -> str:
    """Carbon label of the text state: LOW, MID or HIGH by the two thresholds, ? if unknown."""
    if v is None:
        return "?"
    if v < CARBON_MID_THRESHOLD:
        return "LOW"
    if v < CARBON_HIGH_THRESHOLD:
        return "MID"
    return "HIGH"


# Solar is rendered in kWh on load's scale; no surplus is precomputed.


# last net = net at t-1, the net observation SAC sees; n/a at t<=1.


# ── Calendar labels ──────────────────────────────────────────────────────────
# CityLearn day_type: 1=Mon … 7=Sun, 8=holiday.
_MONTH_NAMES: list[str] = ["?", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_DAY_NAMES:   list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Hol"]


# ── State renderer ────────────────────────────────────────────────────────────
def render_state(snap: list[dict]) -> str:
    """Convert a snapshot (list of building dicts) into an LLM prompt string."""
    if not snap:
        return "(empty snapshot)"
    d0   = snap[0]
    hour = int(d0.get("hour", 1)) - 1

    # Index defensively: an out-of-range day_type renders as "?".
    dt          = int(d0.get("day_type", 1))
    day_label   = _DAY_NAMES[dt - 1] if 1 <= dt <= len(_DAY_NAMES) else "?"
    mn          = int(d0.get("month", 0))
    month_label = _MONTH_NAMES[mn] if 1 <= mn <= 12 else "?"

    prc = d0.get("electricity_pricing", None)
    crb = d0.get("carbon_intensity", None)

    header = (
        f"{month_label}, {day_label} {hour:02d}:00  |  "
        f"price={price_bucket(prc)}  |  carbon={carbon_bucket(crb)}"
    )

    lines = [header, "Buildings:"]
    for i, d in enumerate(snap):
        soc       = d.get("electrical_storage_soc", 0.0)
        load      = d.get("non_shiftable_load", 0.0)
        solar_kwh = float(d.get("solar_kwh", 0.0))  # actual generation, kWh
        line = (
            f"  B{i}: SoC={soc*100:5.1f}%  "
            f"load={load:.2f} kWh  "
            f"solar={solar_kwh:.2f} kWh"
        )
        # After solar: parse_current_socs and the B\d regexes anchor on the prefix.
        ln = d.get("net_electricity_consumption_last", None)
        line += (f"  last net={ln:+.2f} kWh" if ln is not None
                 else "  last net=n/a")
        lines.append(line)
    return "\n".join(lines)


# ── Action parser — discrete CHARGE/DISCHARGE/IDLE bins ───────────────────────
ACTION_RE = re.compile(
    r"<action\s+building\s*=\s*(\d+)\s*>\s*(CHARGE|DISCHARGE|IDLE)_?(\d+)?\s*</action>",
    re.IGNORECASE,
)


def parse_actions(text: str, n_buildings: int) -> list[float]:
    """Extract per-building discrete actions and map to [-1.0, 1.0] floats."""
    acts = [0.0] * n_buildings
    for m in ACTION_RE.finditer(text):
        idx       = int(m.group(1))
        direction = m.group(2).upper()
        amt_str   = m.group(3)

        if direction == "CHARGE" and amt_str:
            val = float(amt_str) / 100.0
        elif direction == "DISCHARGE" and amt_str:
            val = -float(amt_str) / 100.0
        else:
            val = 0.0  # IDLE or malformed (e.g. CHARGE with no number)

        if 0 <= idx < n_buildings:
            acts[idx] = float(np.clip(val, -1.0, 1.0))
    return acts


# ── Action discretisation — continuous float → discrete token ────────────────
# Bin width in % of rated power (20 → 11 tokens, default; 10 → 21 tokens). Set ECLIPSE_ACTION_STEP_PCT
# before import; adapters only run at the width they were trained at.
ACTION_STEP_PCT = int(os.environ.get("ECLIPSE_ACTION_STEP_PCT", "20"))
assert 100 % ACTION_STEP_PCT == 0, "ACTION_STEP_PCT must divide 100 evenly"

ACTION_BUCKETS_PCT = tuple(range(ACTION_STEP_PCT, 101, ACTION_STEP_PCT))
# IDLE band half-width = half a bin step: 0.10 at 11 bins, 0.05 at 21.
IDLE_THRESHOLD = ACTION_STEP_PCT / 200

# Discharging at/below EMPTY_SOC or charging at/above FULL_SOC is clipped to zero by CityLearn.
EMPTY_SOC = 0.03
FULL_SOC  = 0.97


def action_to_token(
    a: float,
    soc: float | None = None,
    idle_threshold: float = IDLE_THRESHOLD,
    empty_soc: float = EMPTY_SOC,
    full_soc: float = FULL_SOC,
) -> str:
    """Map a SAC action ∈ [-1, 1] to a discrete prompt token (round half up to ACTION_STEP_PCT).

    With ``soc`` given, a discharge at soc ≤ empty_soc or a charge at soc ≥ full_soc
    (clipped to zero by CityLearn) becomes ``IDLE``.
    """
    a = float(np.clip(a, -1.0, 1.0))
    if abs(a) < idle_threshold:
        return "IDLE"
    direction = "CHARGE" if a > 0 else "DISCHARGE"
    if soc is not None:
        if direction == "DISCHARGE" and soc <= empty_soc:
            return "IDLE"
        if direction == "CHARGE" and soc >= full_soc:
            return "IDLE"
    units = int(round(abs(a) * 100))                   # 0..100
    step  = ACTION_STEP_PCT
    pct   = ((units + step // 2) // step) * step        # round half up to nearest step
    pct = max(ACTION_BUCKETS_PCT[0], min(ACTION_BUCKETS_PCT[-1], pct))
    return f"{direction}_{pct}"


# ── Discrete action vocabulary — derived tokens, fixed order ──────────────────
# Ordered CHARGE_100 … IDLE … DISCHARGE_100; ACTION_VOCAB_FLOATS[i] is the float of ACTION_VOCAB[i].
ACTION_VOCAB: list[str] = (
    [f"CHARGE_{p}" for p in reversed(ACTION_BUCKETS_PCT)]
    + ["IDLE"]
    + [f"DISCHARGE_{p}" for p in ACTION_BUCKETS_PCT]
)

ACTION_VOCAB_FLOATS: list[float] = (
    [round(p / 100.0, 2) for p in reversed(ACTION_BUCKETS_PCT)]
    + [0.0]
    + [round(-p / 100.0, 2) for p in ACTION_BUCKETS_PCT]
)
assert len(ACTION_VOCAB_FLOATS) == len(ACTION_VOCAB)
# The index→float map must invert parse_actions/action_to_token.
assert all(
    action_to_token(f) == tok for tok, f in zip(ACTION_VOCAB, ACTION_VOCAB_FLOATS)
), "ACTION_VOCAB_FLOATS must round-trip through action_to_token to ACTION_VOCAB"

_VOCAB_IDX: dict[str, int] = {tok: i for i, tok in enumerate(ACTION_VOCAB)}
IDLE_IDX: int = _VOCAB_IDX["IDLE"]  # IDLE's position in the vocab / Q vector


# ── Prompt ────────────────────────────────────────────────────────────────────
def make_prompt(n_buildings: int = 6, cot: bool = True) -> str:
    """The LLM-as-policy system prompt; ``cot=True`` asks for a ``<thought>`` before the actions."""
    action_fmt = "\n".join(
        f"<action building={i}>YOUR_CHOICE</action>" for i in range(n_buildings)
    )
    lo, hi = ACTION_BUCKETS_PCT[0], ACTION_BUCKETS_PCT[-1]
    charge_toks    = ", ".join(f"CHARGE_{p}"    for p in ACTION_BUCKETS_PCT)
    discharge_toks = ", ".join(f"DISCHARGE_{p}" for p in ACTION_BUCKETS_PCT)
    actions_block = (
        f"{charge_toks} — store energy (CHARGE_{lo} = a little, CHARGE_{hi} = the most)\n"
        "IDLE — neither charge nor discharge\n"
        f"{discharge_toks} — release energy (DISCHARGE_{lo} = a little, DISCHARGE_{hi} = the most)"
    )

    per_building_legend = (
        "- per building: SoC (battery charge 0–100%), load (kWh), solar (kWh), last net (kWh\n"
        "  the building drew from the grid last hour; negative = it exported)"
    )

    header = f"""\
You control the batteries of {n_buildings} buildings that share one grid connection.
Each hour, read the state and choose one action per building. Your goal is to cut the
cost and carbon of the grid power the buildings buy, while keeping their combined demand
low and steady across the day.

[State] (this hour only — no forecasts)
- time: month, weekday, hour
- price: LOW or PEAK
- carbon: LOW, MID, or HIGH
{per_building_legend}

[Actions] (one per building)
{actions_block}
"""

    output = (
        "[Output]\n"
        "Reason first, then act. Note your reason in under 25 words, then give one action per building.\n"
        "<thought>…</thought>\n"
        f"{action_fmt}"
    ) if cot else (
        "[Output]\n"
        f"Output exactly {n_buildings} action lines, one per building, and nothing else:\n"
        f"{action_fmt}"
    )
    last_net_mechanics = (
        "\n- The grid also prefers a steady draw: a building's net jumping sharply up or down from\n"
        "  one hour to the next (compare against its last net) strains the shared connection."
    )
    return f"""\
{header}
[How it works]
- Each building runs on its own solar first, buys the shortfall from the grid, and exports
  any solar beyond its load for almost nothing.
- So while solar is above the load, that spare solar is worth more stored than exported — a
  charge keeps it in the battery, up until the battery is nearly full. While solar is below
  the load, charging only pulls from the grid; the battery is better kept in reserve and
  discharged sparingly to help cover the load when grid power is expensive.
- A small charge already captures most of a typical surplus; charging several buildings hard
  in the same hour pulls from the grid and spikes the shared demand.{last_net_mechanics}

{output}
"""


# ── Policy adapter ────────────────────────────────────────────────────────────
def make_batched_policy_llm(
    provider: "LocalHFProvider",
    n_buildings: int = 6,
    system: str | None = None,
    **step_kwargs,
) -> Callable:
    """Bind a provider's ``.step_batch`` into a policy for run_policy_batched.

    Args:
        system: system prompt; None uses the provider's own ``prompt_builder``.
    """
    def batched_policy(snaps: list[list[dict]], t: int):
        state_texts = [render_state(s) for s in snaps]
        return provider.step_batch(
            state_texts,
            system=system,
            n_buildings=n_buildings,
            **step_kwargs,
        )

    return batched_policy


# ── Reference policy ──────────────────────────────────────────────────────────
# The no-control baseline: CityLearn normalises its KPIs against it.
def policy_noop(snap: list[dict], t: int) -> list[float]:
    """The no-control reference: every battery idle."""
    return [0.0] * len(snap)
