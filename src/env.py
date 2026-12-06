"""CityLearn v2 environment factory, reward functions, and state utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from citylearn.citylearn import CityLearnEnv
from citylearn.reward_function import RewardFunction

from src.agent import EMPTY_SOC, FULL_SOC

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
DATASET_ROOT  = _PROJECT_ROOT / "data" / "citylearn_datasets" / "citylearn_challenge_2022_phase_all"
SCHEMA_FILE   = DATASET_ROOT / "schema.json"

# ── Reproducibility ───────────────────────────────────────────────────────
SEED: int = 42

# ── Buildings ─────────────────────────────────────────────────────────────
# citylearn_challenge_2022_phase_all has 17 buildings — valid indices 0–16.
TRAINING_BUILDINGS: list[int] = [0, 1, 2]
HELDOUT_BUILDINGS:  list[int] = [3, 4, 5]
BUILDINGS:          list[int] = [0, 1, 2, 3, 4, 5]

# ── Episode bounds ────────────────────────────────────────────────────────
SIM_START: int = 0
SIM_END:   int = 8759   # full year (8 760 hourly steps, indices 0–8759)

# ── Observation sets ──────────────────────────────────────────────────────
# Observations for SAC's vector input; the SLM reads state via snapshot_state().
OBSERVATIONS: list[str] = [
    "month", "hour", "day_type",
    "electrical_storage_soc",
    "net_electricity_consumption",
    "non_shiftable_load",
    "solar_generation",
    "electricity_pricing",
    "carbon_intensity",
]

ACTIVE_ACTIONS: list[str] = ["electrical_storage"]


# ── Reward function ───────────────────────────────────────────────────────


class MERLINReward(RewardFunction):
    """SAC expert's training reward; five terms, not the MERLIN-paper formula despite the name.

    r_t = -[w1·Ĉ + w2·Ĝ + w3·R̂ + λ_p·P̂ + λ_c·N̂] per building and step: Ĉ, Ĝ = cost and
    carbon on imports; R̂ = |E_t − E_{t−1}| / E_ref; P̂ = (E_t / E_ref)²; N̂ = 1 when
    SoC ≤ 0.03 or ≥ 0.97 and |battery energy| < 0.05 kWh.
    """

    # Same SoC thresholds as the codec's no-op relabel.
    _SOC_FULL  = FULL_SOC
    _SOC_EMPTY = EMPTY_SOC
    _BATT_EPS  = 0.05   # kWh

    def __init__(
        self,
        env_metadata: dict,
        w1:      float = 1.0,
        w2:      float = 0.5,
        w3:      float = 0.3,
        lam_p:   float = 0.3,
        lam_c:   float = 0.5,
        E_ref:   float = 3.0,
        T_base:  float = 0.21,
        O_base:  float = 0.15,
    ):
        super().__init__(env_metadata)
        self.w1, self.w2, self.w3 = w1, w2, w3
        self.lam_p, self.lam_c   = lam_p, lam_c
        self.E_ref, self.T_base, self.O_base = E_ref, T_base, O_base
        # Previous net per building, for ramping.
        self._prev_net: list[float] | None = None

    def calculate(self, observations: list[dict]) -> list[float]:
        n = len(observations)
        if self._prev_net is None or len(self._prev_net) != n:
            self._prev_net = [float(o.get("net_electricity_consumption", 0.0))
                              for o in observations]

        rewards: list[float] = []
        new_prev: list[float] = []
        for i, o in enumerate(observations):
            net    = float(o.get("net_electricity_consumption", 0.0))
            price  = float(o.get("electricity_pricing", 0.0))
            carbon = float(o.get("carbon_intensity", 0.0))
            soc    = float(o.get("electrical_storage_soc", 0.0))
            load   = float(o.get("non_shiftable_load", 0.0))
            solar  = float(o.get("solar_generation", 0.0))

            import_e = max(net, 0.0) / self.E_ref
            C_hat = import_e * (price  / self.T_base)
            G_hat = import_e * (carbon / self.O_base)
            R_hat = abs(net - self._prev_net[i]) / self.E_ref
            P_hat = (net / self.E_ref) ** 2

            # Battery energy = net − (load − solar); a no-op when ~0 at a SoC boundary.
            batt_energy = net - (load - solar)
            at_boundary = (soc >= self._SOC_FULL) or (soc <= self._SOC_EMPTY)
            inactive    = abs(batt_energy) < self._BATT_EPS
            N_hat = 1.0 if (at_boundary and inactive) else 0.0

            r = -(self.w1 * C_hat
                  + self.w2 * G_hat
                  + self.w3 * R_hat
                  + self.lam_p * P_hat
                  + self.lam_c * N_hat)
            rewards.append(float(r))
            new_prev.append(net)

        self._prev_net = new_prev
        return [float(sum(rewards))] if self.central_agent else rewards


# ── Schema loader ─────────────────────────────────────────────────────────

def load_schema() -> dict:
    """Load schema.json and patch root_directory to an absolute path."""
    with open(SCHEMA_FILE) as f:
        schema = json.load(f)
    schema["root_directory"] = str(DATASET_ROOT.resolve())
    return schema


def load_schema_for(schema_id: str | dict | None) -> dict | str:
    """Resolve CityLearnEnv's ``schema=`` argument, preferring the committed local dataset."""
    if schema_id is None:
        return load_schema()
    if isinstance(schema_id, dict):
        return schema_id
    local = _PROJECT_ROOT / "data" / "citylearn_datasets" / schema_id
    if (local / "schema.json").is_file():
        with open(local / "schema.json") as f:
            schema = json.load(f)
        schema["root_directory"] = str(local.resolve())
        return schema
    return schema_id


# ── Environment factory ───────────────────────────────────────────────────

def make_env(
    buildings: list[int] | None = None,
    start: int = SIM_START,
    end: int | None = None,
    length: int | None = None,
    schema_id: str | dict | None = None,
    session_name: str | None = None,
    render_mode: str = "end",
    artifacts_dir: Path | None = None,
    seed: int = SEED,
) -> CityLearnEnv:
    """Build a CityLearnEnv with the thesis configuration.

    Args:
        buildings: building indices (default 0–5).
        end: inclusive last step; length: steps from start (takes precedence).
        schema_id: None = local schema.json; a dataset id = its committed copy under
            data/citylearn_datasets/ if present; a dict = used as-is.
        seed: CityLearn random_seed (default 42); also fixes the battery curves,
            which the 2022 schema leaves unspecified.
    """
    if length is not None:
        end = start + length - 1
    elif end is None:
        end = SIM_END

    kwargs: dict[str, Any] = dict(
        schema=load_schema_for(schema_id),
        buildings=buildings if buildings is not None else BUILDINGS,
        central_agent=False,
        active_actions=ACTIVE_ACTIONS,
        active_observations=OBSERVATIONS,
        random_seed=seed,
        simulation_start_time_step=start,
        simulation_end_time_step=end,
    )

    if session_name:
        render_dir = (
            artifacts_dir or (_PROJECT_ROOT / "notebooks" / "artifacts")
        ) / "SimulationData"
        render_dir.mkdir(parents=True, exist_ok=True)
        kwargs.update(
            render_mode=render_mode,
            render_directory=str(render_dir),
            render_session_name=session_name,
        )

    env = CityLearnEnv(**kwargs)
    env.reward_function = MERLINReward(env.get_metadata())
    return env


# ── State snapshot ────────────────────────────────────────────────────────

def snapshot_state(env: CityLearnEnv) -> list[dict]:
    """Read the district state from the building objects (the obs-vector SoC and net are stale)."""
    out = []

    def _at(arr, idx: int):
        """Safe index — clamps to [0, len(arr)-1] so t-1 at t=0 is fine."""
        return arr[max(0, min(idx, len(arr) - 1))]

    for b in env.buildings:
        t = env.time_step
        hour = int(_at(b.energy_simulation.hour, t))

        rec = {
            "month":                            int(_at(b.energy_simulation.month, t)),
            "day_type":                         int(_at(b.energy_simulation.day_type, t)),
            "hour":                             hour,
            "electricity_pricing":              float(_at(b.pricing.electricity_pricing, t)),
            "carbon_intensity":                 float(_at(b.carbon_intensity.carbon_intensity, t)),
            # PV generation in kWh (CityLearn stores it negative).
            "solar_kwh":                        -float(_at(b.solar_generation, t)),
            "non_shiftable_load":               float(_at(b.non_shiftable_load, t)),
            "electrical_storage_soc":           float(_at(b.electrical_storage.soc, t - 1)),
            # Net at t-1; None at t<=1 (CityLearn overwrites index 0 on the first step).
            "net_electricity_consumption_last": (
                float(_at(b.net_electricity_consumption, t - 1))
                if t > 1 else None
            ),
        }
        out.append(rec)
    return out
