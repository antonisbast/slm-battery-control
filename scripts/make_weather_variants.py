"""Perturbed copies of ``citylearn_challenge_2022_phase_all`` under data/citylearn_datasets/<id>__<variant>/.

Solar factors scale PV generation and irradiance (forecasts by the factor of the hour they
forecast); other columns are copied unchanged. Variants: pv070, pv120, clouds, darkspells
(solar); load120; tariff_early / tariff_late (peak window shifted); price150 / price250 /
price400 (all prices scaled).

Usage:
  python scripts/make_weather_variants.py            # every variant
  python scripts/make_weather_variants.py --variants clouds --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATASET = "citylearn_challenge_2022_phase_all"
SRC = REPO / "data" / "citylearn_datasets" / DATASET
PV_CAP = 1000.0                       # W/kW: inverter AC output cannot exceed the PV rating
CLOUD_SIGMA = 0.35
FORECAST_LAGS = {1: 6, 2: 12, 3: 24}  # predicted_k forecasts the value k-th lag hours ahead
IRRADIANCE = ("diffuse_solar_irradiance", "direct_solar_irradiance")
SPELL_DAYS, SPELL_FACTOR = 5, 0.20
TARIFF_SHIFT = 3                      # hours
LOAD_FACTOR = 1.20
SOLAR_VARIANTS = ("pv070", "pv120", "clouds", "darkspells")
PRICE_LEVELS = {"price150": 1.5, "price250": 2.5, "price400": 4.0}
VARIANTS = (*SOLAR_VARIANTS, "load120", "tariff_early", "tariff_late", *PRICE_LEVELS)

log = logging.getLogger("weather_variants")


def hourly_factor(variant: str, n_hours: int, seed: int) -> np.ndarray:
    """Per-hour multiplicative factor on solar (PV and irradiance) for a variant."""
    if variant == "pv070":
        return np.full(n_hours, 0.70)
    if variant == "pv120":
        return np.full(n_hours, 1.20)
    if variant == "clouds":
        rng = np.random.default_rng(seed)
        days = rng.lognormal(mean=-CLOUD_SIGMA ** 2 / 2, sigma=CLOUD_SIGMA, size=n_hours // 24)
        return np.repeat(np.clip(days, 0.1, 1.5), 24)
    if variant == "darkspells":
        rng = np.random.default_rng(seed)
        days = np.ones(n_hours // 24)
        for m0 in range(0, len(days), 30):         # ~one spell per month of the episode
            start = m0 + int(rng.integers(0, 30 - SPELL_DAYS))
            days[start:min(start + SPELL_DAYS, len(days))] = SPELL_FACTOR
        return np.repeat(days, 24)
    if variant in ("load120", "tariff_early", "tariff_late", *PRICE_LEVELS):
        return np.ones(n_hours)
    raise ValueError(f"unknown variant {variant!r}")


def sha256_dir(path: Path) -> str:
    """SHA-256 over the sorted CSV files of a dataset folder."""
    h = hashlib.sha256()
    for f in sorted(path.glob("*.csv")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def make_variant(variant: str, seed: int) -> Path:
    """Write one perturbed dataset folder and its ``variant_meta.json``."""
    out = SRC.parent / f"{DATASET}__{variant}"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    schema = json.loads((SRC / "schema.json").read_text())

    weather = pd.read_csv(SRC / "weather.csv")
    n = len(weather)
    f = hourly_factor(variant, n, seed)
    idx = np.arange(n)
    for col in IRRADIANCE:
        weather[col] = weather[col] * f
        for k, lag in FORECAST_LAGS.items():
            weather[f"{col}_predicted_{k}"] = weather[f"{col}_predicted_{k}"] * f[(idx + lag) % n]
    weather.to_csv(out / "weather.csv", index=False)

    pv_before, pv_after, capped = 0.0, 0.0, 0
    for b in schema["buildings"].values():
        name = b["energy_simulation"]
        sim = pd.read_csv(SRC / name)
        if len(sim) != n:
            raise ValueError(f"{name}: {len(sim)} rows vs weather {n}")
        raw = sim["solar_generation"].to_numpy(dtype=float) * f
        capped += int((raw > PV_CAP).sum())
        pv_before += float(sim["solar_generation"].sum())
        sim["solar_generation"] = np.minimum(raw, PV_CAP) if variant in SOLAR_VARIANTS else sim["solar_generation"]
        pv_after += float(sim["solar_generation"].sum())
        if variant == "load120":
            sim["non_shiftable_load"] = sim["non_shiftable_load"] * LOAD_FACTOR
        sim.to_csv(out / name, index=False)

    if variant in ("tariff_early", "tariff_late"):
        # Roll every pricing column (actual + forecasts) by the same shift.
        shift = -TARIFF_SHIFT if variant == "tariff_early" else TARIFF_SHIFT
        pricing = pd.read_csv(SRC / "pricing.csv")
        pricing = pd.DataFrame(np.roll(pricing.to_numpy(), shift, axis=0), columns=pricing.columns)
        pricing.to_csv(out / "pricing.csv", index=False)
    if variant in PRICE_LEVELS:
        pricing = pd.read_csv(SRC / "pricing.csv") * PRICE_LEVELS[variant]
        pricing.to_csv(out / "pricing.csv", index=False)

    meta = {"source": DATASET, "variant": variant, "seed": seed, "pv_cap_w_per_kw": PV_CAP,
            "cloud_sigma": CLOUD_SIGMA if variant == "clouds" else None,
            "spell": {"days": SPELL_DAYS, "factor": SPELL_FACTOR} if variant == "darkspells" else None,
            "load_factor": LOAD_FACTOR if variant == "load120" else None,
            "tariff_shift_h": {"tariff_early": -TARIFF_SHIFT, "tariff_late": TARIFF_SHIFT}.get(variant),
            "price_factor": PRICE_LEVELS.get(variant),
            "factor_mean": float(f.mean()), "factor_min": float(f.min()), "factor_max": float(f.max()),
            "pv_energy_ratio": pv_after / pv_before, "capped_hours": capped,
            "csv_sha256": sha256_dir(out)}
    (out / "variant_meta.json").write_text(json.dumps(meta, indent=1))
    log.info("%-7s PV energy ×%.3f  factor mean %.3f [%.2f, %.2f]  capped hours %d  -> %s",
             variant, meta["pv_energy_ratio"], meta["factor_mean"], meta["factor_min"],
             meta["factor_max"], capped, out.name)
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for the clouds/darkspells variants")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for v in args.variants:
        make_variant(v, args.seed)


if __name__ == "__main__":
    main()
