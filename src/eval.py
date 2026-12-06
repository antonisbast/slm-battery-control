"""KPI evaluation: 2022 CityLearn Challenge ratios (1.0 = no control, lower is better) and
absolute KPIs in native units.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from citylearn.citylearn import CityLearnEnv

# ── KPI column names (CityLearn v2 evaluate_v2 output) ────────────────────

CHALLENGE_KPIS: dict[str, str] = {
    "C  — cost":        "district_cost_ratio_to_baseline_total_ratio",
    "G  — carbon":      "district_emissions_ratio_to_baseline_total_ratio",
    "R  — ramping":     "district_energy_grid_shape_quality_ramping_average_to_baseline_ratio",
    "1L — load factor": "district_energy_grid_shape_quality_load_factor_penalty_daily_average_to_baseline_ratio",
}

# ── Absolute (non-ratio) KPI column names ─────────────────────────────────
# Cost is USD (Californian TOU tariff); _eur suffixes follow CityLearn's names.

ABSOLUTE_KPIS: dict[str, str] = {
    "cost (USD)":               "district_cost_total_control_eur",
    "cost savings (USD)":       "district_cost_total_delta_eur",
    "carbon (kgCO2)":           "district_emissions_total_control_kgco2",
    "carbon savings (kgCO2)":   "district_emissions_total_delta_kgco2",
    "grid import (kWh)":        "district_energy_grid_total_import_control_kwh",
    "grid export (kWh)":        "district_energy_grid_total_export_control_kwh",
    "net exchange (kWh)":       "district_energy_grid_total_net_exchange_control_kwh",
    "solar generation (kWh)":   "district_solar_self_consumption_total_generation_kwh",
    "PV exported (kWh)":        "district_solar_self_consumption_total_export_kwh",
    "self-consumption ratio":   "district_solar_self_consumption_ratio_self_consumption_ratio",
    "battery throughput (kWh)": "district_battery_total_throughput_kwh",
}

# Derived ratio appended by absolute_kpis: solar generation / grid import.
_ZNE_RATIO_NAME = "ZNE ratio (solar / import)"

# ── Result container ───────────────────────────────────────────────────────

@dataclass
class EvalResult:
    """Holds all KPIs for one agent / environment pair."""
    label:     str
    challenge: pd.Series = field(default_factory=pd.Series)
    absolute:  pd.Series = field(default_factory=pd.Series)

    # ── Convenience accessors ──────────────────────────────────────────────

    @property
    def phase1(self) -> float:
        """Phase I score: (C + G) / 2."""
        return float(self.challenge["Phase I (C+G)/2"])

    @property
    def combined(self) -> float:
        """Combined score: (C + G + D) / 3, D = (R + 1-L) / 2."""
        return float(self.challenge["Combined (C+G+D)/3"])


# ── Low-level helpers ──────────────────────────────────────────────────────

def district_kpis(env: CityLearnEnv) -> pd.Series:
    """Extract district-level KPIs from env.evaluate_v2() as a Series."""
    df = env.evaluate_v2()
    mask = df["level"].astype(str).str.lower() == "district"
    return df[mask].set_index("cost_function")["value"].astype(float)


# ── Primary evaluation functions ───────────────────────────────────────────

def challenge_score(
    env: CityLearnEnv, label: str, *, kpis: pd.Series | None = None
) -> pd.Series:
    """Compute the 2022 Challenge scores from env.evaluate_v2().

    Phase I = (C + G) / 2; D = (R + (1-L)) / 2; Combined = (C + G + D) / 3.
    """
    d = kpis if kpis is not None else district_kpis(env)
    C   = float(d[CHALLENGE_KPIS["C  — cost"]])
    G   = float(d[CHALLENGE_KPIS["G  — carbon"]])
    R   = float(d[CHALLENGE_KPIS["R  — ramping"]])
    oml = float(d[CHALLENGE_KPIS["1L — load factor"]])
    D   = (R + oml) / 2
    return pd.Series(
        {
            "C  — cost":            round(C,              4),
            "G  — carbon":          round(G,              4),
            "R  — ramping":         round(R,              4),
            "1L — load factor":     round(oml,            4),
            "Phase I (C+G)/2":      round((C + G) / 2,   4),
            "Combined (C+G+D)/3":   round((C + G + D) / 3, 4),
        },
        name=label,
    )


def absolute_kpis(
    env: CityLearnEnv, label: str, *, kpis: pd.Series | None = None
) -> pd.Series:
    """Native-unit district KPIs from env.evaluate_v2(), plus self-consumption and ZNE ratios.

    Valid in every window, unlike the cost ratio C, which degenerates when the
    no-control baseline is a net exporter.
    """
    d = kpis if kpis is not None else district_kpis(env)
    missing = [c for c in ABSOLUTE_KPIS.values() if c not in d.index]
    if missing:
        raise KeyError(
            "Absolute KPI columns missing from env.evaluate_v2() — "
            f"expected {missing}. Check that CityLearn ≥ 2.6.0b2 is installed."
        )
    out = {name: round(float(d[col]), 3) for name, col in ABSOLUTE_KPIS.items()}
    # Derived zero-net-energy ratio (solar generation / grid import).
    imp = float(d[ABSOLUTE_KPIS["grid import (kWh)"]])
    gen = float(d[ABSOLUTE_KPIS["solar generation (kWh)"]])
    out[_ZNE_RATIO_NAME] = round(gen / max(imp, 1e-6), 4)
    return pd.Series(out, name=label)


def evaluate(env: CityLearnEnv, label: str) -> EvalResult:
    """Run challenge_score and absolute_kpis in one call (one evaluate_v2())."""
    d = district_kpis(env)
    return EvalResult(
        label=label,
        challenge=challenge_score(env, label, kpis=d),
        absolute=absolute_kpis(env, label, kpis=d),
    )


# ── Multi-agent comparison ─────────────────────────────────────────────────

def comparison_table(results: list[EvalResult]) -> pd.DataFrame:
    """Build the challenge-score DataFrame from a list of EvalResults."""
    challenge_df = pd.DataFrame([r.challenge for r in results])
    challenge_df.index = [r.label for r in results]
    return challenge_df


def absolute_table(results: list[EvalResult]) -> pd.DataFrame:
    """Build the absolute-KPI DataFrame from a list of EvalResults."""
    df = pd.DataFrame([r.absolute for r in results])
    df.index = [r.label for r in results]
    return df
