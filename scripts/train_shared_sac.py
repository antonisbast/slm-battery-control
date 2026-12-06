"""Parameter-shared SAC baseline: one set of networks, replay buffer and normalisation for every
building (observation encoders stay per env). Checkpoints after every episode; resumable.

Usage (GPU machine, venv active):
  python scripts/train_shared_sac.py                       # 40 episodes, seed 42
  python scripts/train_shared_sac.py --episodes 1 --steps 400 --out /tmp/x   # smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from citylearn.agents.sac import SAC  # noqa: E402
from citylearn.rl import ReplayBuffer  # noqa: E402

from src.env import make_env  # noqa: E402

log = logging.getLogger("shared_sac")
SEED, EPISODES, ACTION_SCALING = 42, 40, 1.0  # = notebooks/03_sac_distill_dataset.ipynb


class SharedSAC(SAC):
    """CityLearn SAC with one set of networks, one replay buffer and one normalisation."""

    def __init__(self, env: Any, **kwargs: Any) -> None:
        super().__init__(env, **kwargs)
        n = len(self.action_space)
        for name in ("soft_q_net1", "soft_q_net2", "target_soft_q_net1", "target_soft_q_net2", "policy_net",
                     "soft_q_optimizer1", "soft_q_optimizer2", "policy_optimizer", "target_entropy"):
            lst = getattr(self, name)
            for i in range(1, n):
                lst[i] = lst[0]
        shared = ReplayBuffer(int(self.replay_buffer_capacity) * n)
        self.replay_buffer = [shared] * n
        self.shared_normalized = False

    def update(self, observations: List[List[float]], actions: List[List[float]], reward: List[float],
               next_observations: List[List[float]], terminated: bool, truncated: bool) -> None:
        """Push every building's transition into the shared buffer, then update the shared nets."""
        buf = self.replay_buffer[0]
        for i, (o, a, r, n_) in enumerate(zip(observations, actions, reward, next_observations)):
            o = self.get_encoded_observations(i, o)
            n_ = self.get_encoded_observations(i, n_)
            if self.shared_normalized:
                o = self.get_normalized_observations(i, o)
                n_ = self.get_normalized_observations(i, n_)
                r = self.get_normalized_reward(i, r)
            buf.push(o, a, r, n_, terminated)

        if self.time_step < self.standardize_start_time_step or self.batch_size > len(buf):
            return
        n_b = len(self.action_space)
        if not self.shared_normalized:
            X = np.array([j[0] for j in buf.buffer], dtype=float)
            mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0) + 1e-5
            R = np.array([j[2] for j in buf.buffer], dtype=float)
            r_mean, r_std = float(np.nanmean(R)), float(np.nanstd(R)) / self.reward_scaling + 1e-5
            self.norm_mean, self.norm_std = [mean] * n_b, [std] * n_b
            self.r_norm_mean, self.r_norm_std = [r_mean] * n_b, [r_std] * n_b
            buf.buffer = [(np.hstack(self.get_normalized_observations(0, o).reshape(1, -1)[0]), a,
                           self.get_normalized_reward(0, r),
                           np.hstack(self.get_normalized_observations(0, n_).reshape(1, -1)[0]), d)
                          for o, a, r, n_, d in buf.buffer]
            self.shared_normalized = True
            self.normalized = [True] * n_b
        self._gradient_steps(self.update_per_time_step * n_b)

    def _gradient_steps(self, k: int) -> None:
        """``k`` soft actor-critic updates of the shared networks (the original update, index 0)."""
        import torch

        buf, dev = self.replay_buffer[0], self.device
        for _ in range(k):
            o, a, r, n_, d = buf.sample(self.batch_size)
            o, n_, a = (torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev) for x in (o, n_, a))
            r = torch.as_tensor(np.asarray(r), dtype=torch.float32, device=dev).unsqueeze(1)
            d = torch.as_tensor(np.asarray(d), dtype=torch.float32, device=dev).unsqueeze(1)
            with torch.no_grad():
                na, nlp, _ = self.policy_net[0].sample(n_)
                tq = torch.min(self.target_soft_q_net1[0](n_, na), self.target_soft_q_net2[0](n_, na)) - self.alpha * nlp
                q_target = r + (1 - d) * self.discount * tq
            for net, opt in ((self.soft_q_net1[0], self.soft_q_optimizer1[0]), (self.soft_q_net2[0], self.soft_q_optimizer2[0])):
                loss = self.soft_q_criterion(net(o, a), q_target)
                opt.zero_grad()
                loss.backward()
                opt.step()
            pa, lp, _ = self.policy_net[0].sample(o)
            qn = torch.min(self.soft_q_net1[0](o, pa), self.soft_q_net2[0](o, pa))
            pl = (self.alpha * lp - qn).mean()
            self.policy_optimizer[0].zero_grad()
            pl.backward()
            self.policy_optimizer[0].step()
            for tgt, src in ((self.target_soft_q_net1[0], self.soft_q_net1[0]), (self.target_soft_q_net2[0], self.soft_q_net2[0])):
                for tp, p in zip(tgt.parameters(), src.parameters()):
                    tp.data.copy_(tp.data * (1.0 - self.tau) + p.data * self.tau)


def shared_view(trained: SharedSAC, env: Any) -> SharedSAC:
    """A SharedSAC on ``env`` (its own encoders) carrying the trained shared policy and statistics."""
    agent = SharedSAC(env, seed=SEED, action_scaling_coefficienct=ACTION_SCALING)
    agent.policy_net[0].load_state_dict(trained.policy_net[0].state_dict())
    n = len(agent.action_space)
    agent.norm_mean, agent.norm_std = [trained.norm_mean[0]] * n, [trained.norm_std[0]] * n
    agent.r_norm_mean, agent.r_norm_std = [trained.r_norm_mean[0]] * n, [trained.r_norm_std[0]] * n
    agent.shared_normalized, agent.normalized = True, [True] * n
    return agent


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--steps", type=int, default=None, help="episode length (smoke test only)")
    ap.add_argument("--out", default=str(Path.home() / "eclipse-runs" / "shared_sac"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "checkpoint.pkl"
    env_kw = {"start": 0, "length": args.steps} if args.steps else {}

    if ck.exists():
        with open(ck, "rb") as f:
            state = pickle.load(f)
        agent, done = state["agent"], state["episodes_done"]
        log.info("resuming after %d episodes", done)
    else:
        np.random.seed(SEED)
        env = make_env(seed=SEED, **env_kw)
        agent = SharedSAC(env, seed=SEED, action_scaling_coefficienct=ACTION_SCALING)
        assert agent.action_scaling_coefficient == ACTION_SCALING
        done = 0
    (out / "config.json").write_text(json.dumps({
        "seed": SEED, "episodes": args.episodes, "action_scaling": ACTION_SCALING, "buildings": "make_env default (0-5)",
        "hidden_dimension": agent.hidden_dimension, "lr": agent.lr, "batch_size": agent.batch_size,
        "update_per_time_step": agent.update_per_time_step, "replay_capacity_shared": agent.replay_buffer[0].capacity
        if hasattr(agent.replay_buffer[0], "capacity") else None,
        "standardize_start_time_step": agent.standardize_start_time_step,
        "end_exploration_time_step": agent.end_exploration_time_step}, indent=1, default=str))

    while done < args.episodes:
        t0 = time.time()
        last = done == args.episodes - 1
        agent.learn(episodes=1, deterministic_finish=last)
        done += 1
        with open(ck.with_suffix(".tmp"), "wb") as f:
            pickle.dump({"agent": agent, "episodes_done": done}, f)
        ck.with_suffix(".tmp").replace(ck)
        log.info("episode %d/%d in %.0fs", done, args.episodes, time.time() - t0)

    with open(out / "shared_sac.pkl", "wb") as f:
        pickle.dump(agent, f)
    log.info("saved %s", out / "shared_sac.pkl")


if __name__ == "__main__":
    main()
