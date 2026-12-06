# Rationale judge rubric, version 2 (RQ3)

Frozen 2026-10-17, before any v2 item was read. It replaces v1 (`rationale_judge_rubric.md`),
whose 400 scores are kept only as a disclosed pilot. The changes follow the methodology review
(`reports/Rationale evaluation methodology.md`): a three-level scale as in Belouadah et al. (2025),
"no checkable fact" becomes N/A instead of a mid score, specificity is replaced by coverage of
decisive factors (fidelity / Co-12 completeness), and trust becomes a secondary acceptability
judgement that is never headlined. The same wording is used for every rater, human or LLM.

## Task context given to every rater

A controller sets each building's battery for the next hour. Each battery holds 6.4 kWh with 5 kW
rated power; each building has rooftop PV. The state shows the hour, a price label (PEAK in the
evening tariff window, otherwise LOW), a carbon label (LOW / MID / HIGH) and, per building, the
battery state of charge (SoC), this hour's load and solar (kWh) and last hour's net grid exchange.
Actions: IDLE, CHARGE_x or DISCHARGE_x, x = 20–100 % of rated power (20 % ≈ 1 kWh in an hour).

Battery economics:
- Solar surplus (solar > load) is the best energy to store: free and carbon-free. Exported
  surplus earns little.
- Discharging pays most at PEAK, sized to the building's own shortfall (load − solar); discharging
  beyond it exports cheaply.
- A charge–discharge cycle loses about 19 % of the energy, so charging from the grid only pays
  when the later price is much higher (it is: PEAK ≈ 2× LOW) and is worse at high carbon.
- A full battery cannot charge; an empty one cannot discharge.

Decisive factors (the list coverage is judged against): solar surplus or shortfall per building,
the price label, battery bounds (full / empty), the building's own shortfall at PEAK, and the
carbon label when the action draws from or relieves the grid.

## Criteria (score 2 / 1 / 0)

**Factual grounding** — every fact the rationale states about the state is true.
2 all stated facts correct (rounding-level imprecision allowed) · 1 one error, or a qualitative
label clearly off · 0 two or more errors, or a claim contradicting the state. **N/A** if the
rationale states no checkable fact.

**Action consistency** — the stated reasoning implies the actions actually taken, building by
building (direction, and magnitude where the rationale states one).
2 every building's action follows from the reasoning · 1 one building not covered or ambiguous ·
0 the reasoning argues for different actions than those taken.

**Soundness** — judged against the battery economics above, the argument is a good reason for the
actions in this state. The argument is judged, not whether a better action existed.
2 correct mechanism and a correct link to cost or carbon · 1 no error, but vague, incomplete or
weakly linked · 0 economically or physically wrong (e.g. grid-charging at PEAK, discharging an
empty battery, "low price so discharge", charging a full battery).

**Coverage of decisive factors** — the rationale names the decisive factors present in this hour.
2 names every decisive factor present, for the buildings that act · 1 names some, or only
generically ("conditions favour charging") · 0 names none, or a template that fits any hour.

**Acceptability** (secondary, never headlined) — reading only this rationale, would a
domain-literate reviewer accept the decision?
2 accept as stated · 1 accept only after checking the numbers · 0 reject.

## Rules

- Judge only from the state and the answer shown; each item on its own; dimensions independently.
- Record a one-line reason for any score below 2.
- Carried over from the v1 pilot (settled before v2 scoring): a night-time discharge sized to the
  load is acceptable (soundness ≥ 1); grid charging at night is sound in winter (Nov–Feb) and weak
  in summer (May–Sep, solar will refill); grid charging at HIGH carbon is weak.

## Measured automatically, not rated

Template genericity (near-duplicate rate across hours), length (words), per-field grounding error
and per-building action agreement (`scripts/rationale_analysis.py`), and faithfulness under
intervention (`scripts/rationale_faithfulness.py`).
