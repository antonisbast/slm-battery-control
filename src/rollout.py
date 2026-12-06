"""Rollout drivers: run_policy, run_policy_batched (N windows in lockstep), run_sac."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from citylearn.citylearn import CityLearnEnv
from citylearn.agents.sac import SAC

from src.agent import render_state
from src.env import make_env, snapshot_state


def _unpack_policy_result(
    result: "list[float] | tuple[list[float], str, bool]", t: int, snap: list[dict], raw_log: list[dict]
) -> tuple[list[float], bool]:
    """Normalise a policy_fn return value."""
    if isinstance(result, tuple):
        acts, raw, fb = result
        raw_log.append({
            "t": t, "state_text": render_state(snap),
            "raw": raw, "fallback": bool(fb),
        })
        return acts, bool(fb)
    return result, False


def _step_row(
    name: str,
    t: int,
    snap: list[dict],
    acts: list[float],
    reward: "list[float] | np.ndarray",
    post: list[dict],
) -> dict:
    """One per-step result row — shared by every rollout driver."""
    n = len(acts)
    return {
        "policy": name, "t": t,
        "price": snap[0]["electricity_pricing"],
        "reward_sum": float(np.sum(reward)),
        **{f"a{i}":   acts[i]                                     for i in range(n)},
        **{f"r{i}":   float(reward[i])                            for i in range(n)},
        **{f"soc{i}": post[i]["electrical_storage_soc"]           for i in range(n)},
        **{f"net{i}": post[i]["net_electricity_consumption_last"] for i in range(n)},
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Rollouts
# ──────────────────────────────────────────────────────────────────────────────

def run_policy(
    name: str,
    policy_fn: Callable,
    start: int,
    length: int,
    env_factory: Callable | None = None,
) -> tuple[pd.DataFrame, CityLearnEnv, list[dict]]:
    """Single-agent rollout; policy_fn sees all buildings.

    ``policy_fn(snap, t)`` returns ``list[float]``, or ``(actions, raw, fallback)`` for
    LLM policies (raw text logged in raw_log).
    """
    factory = env_factory or _default_env_factory
    env = factory(start=start, end=start + length - 1)
    env.reset()

    rows: list[dict] = []
    raw_log: list[dict] = []
    done, t, t0 = False, 0, time.time()

    while not done:
        snap = snapshot_state(env)
        acts, _fb = _unpack_policy_result(policy_fn(snap, t), t, snap, raw_log)

        _obs, reward, terminated, truncated, _ = env.step([[float(a)] for a in acts])
        done = bool(terminated or truncated)
        post = snapshot_state(env)

        rows.append(_step_row(name, t, snap, acts, reward, post))
        t += 1

    df    = pd.DataFrame(rows)
    n_fb  = sum(1 for r in raw_log if r["fallback"])
    fb_msg = f" | fallbacks={n_fb}/{len(raw_log)}" if raw_log else ""
    print(f"[{name}] {t} steps in {time.time()-t0:.1f}s | "
          f"reward={df['reward_sum'].sum():.4f}{fb_msg}")
    return df, env, raw_log


def run_policy_batched(
    names: list[str],
    batched_policy: Callable,
    windows: list[tuple[int, int]],
    env_factory: Callable | None = None,
    progress_every: int = 0,
) -> list[tuple[pd.DataFrame, CityLearnEnv, list[dict]]]:
    """Roll N equal-length windows in lockstep, one batched policy call per step.

    Args:
        batched_policy: ``f(snaps, t)`` returning one ``(actions, raw, fallback)`` per snapshot.
        windows: ``(start, length)`` per window; all lengths must be equal.
    """
    factory = env_factory or _default_env_factory
    if len(names) != len(windows):
        raise ValueError("names and windows must have the same length.")
    if len({length for _, length in windows}) != 1:
        raise ValueError("run_policy_batched requires equal-length windows.")

    envs = [factory(start=s, end=s + L - 1) for s, L in windows]
    for env in envs:
        env.reset()

    rows:     list[list[dict]] = [[] for _ in envs]
    raw_logs: list[list[dict]] = [[] for _ in envs]
    done, t, t0 = False, 0, time.time()

    while not done:
        snaps   = [snapshot_state(env) for env in envs]
        results = batched_policy(snaps, t)

        for i, env in enumerate(envs):
            acts, raw, fb = results[i]
            raw_logs[i].append({
                "t": t, "state_text": render_state(snaps[i]),
                "raw": raw, "fallback": bool(fb),
            })
            _obs, reward, terminated, truncated, _ = env.step(
                [[float(a)] for a in acts]
            )
            post = snapshot_state(env)
            rows[i].append(_step_row(names[i], t, snaps[i], acts, reward, post))

        done = bool(terminated or truncated)
        t += 1
        if progress_every and t % progress_every == 0:
            elapsed = time.time() - t0
            tot     = windows[0][1]
            eta     = elapsed / t * (tot - t) if t else 0
            print(f"  [batched] t={t}/{tot}  "
                  f"elapsed={elapsed:.0f}s  ETA≈{eta:.0f}s", flush=True)

    out: list[tuple[pd.DataFrame, CityLearnEnv, list[dict]]] = []
    for i, env in enumerate(envs):
        df   = pd.DataFrame(rows[i])
        n_fb = sum(1 for r in raw_logs[i] if r["fallback"])
        print(f"[{names[i]}] {t} steps | "
              f"reward={df['reward_sum'].sum():.4f} | fallbacks={n_fb}/{t}")
        out.append((df, env, raw_logs[i]))
    print(f"[batched] {len(envs)} windows × {t} steps "
          f"in {time.time() - t0:.1f}s")
    return out


def run_sac(
    name: str,
    agent: SAC,
    start: int,
    length: int,
    env_factory: Callable | None = None,
) -> tuple[pd.DataFrame, CityLearnEnv]:
    """Inference-only rollout of a trained CityLearn SAC agent (same schema as run_policy).

    Uses get_post_exploration_prediction: predict() overflows its action buffer on a loaded agent.
    """
    factory = env_factory or _default_env_factory
    env = factory(start=start, end=start + length - 1)
    obs, _ = env.reset()

    rows: list[dict] = []
    done, t, t0 = False, 0, time.time()

    while not done:
        snap    = snapshot_state(env)
        actions = agent.get_post_exploration_prediction(obs, deterministic=True)
        acts    = [float(a[0]) for a in actions]

        obs, reward, terminated, truncated, _ = env.step(actions)
        done = bool(terminated or truncated)
        post = snapshot_state(env)

        rows.append(_step_row(name, t, snap, acts, reward, post))
        t += 1

    df = pd.DataFrame(rows)
    print(f"[{name}] {t} steps in {time.time()-t0:.1f}s | reward={df['reward_sum'].sum():.4f}")
    return df, env


def _default_env_factory(start: int, end: int) -> CityLearnEnv:
    return make_env(start=start, end=end)
