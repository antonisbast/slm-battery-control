"""SAC-to-SLM behaviour-cloning distillation: dataset, SFT loss, validation.

* **Dataset**: ``dump_sac_trajectory_jsonl`` writes per-step
  ``(state_text, action_tokens)`` rows (two 3-building slices per step), with
  the physical-no-op relabel, the supervision mask, and row filtering.
* **SFT loss**: class-balanced weights and the decision-only weighted
  cross-entropy (example builder, collator, trainer), plus the periodic
  train/val split.
* **Validation**: action-MSE metrics and the early-stop callback.

``action_to_token`` discretises SAC's ``[-1, 1]`` action into the token
vocabulary (11 tokens, or 21 with ``ECLIPSE_ACTION_STEP_PCT=10``); with SoC
supplied, physical no-ops (discharge from empty, charge into full) become
``IDLE``. The SFT prompt is ``make_prompt(cot=False)``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

if TYPE_CHECKING:  # type hints only; torch is imported lazily where it is used
    import torch

# ── The state renderer and the action codec live in src.agent ─────────────
from src.agent import (
    render_state,
    parse_actions,
    ACTION_RE,
    IDLE_THRESHOLD,
    action_to_token,
    ACTION_VOCAB,
    ACTION_VOCAB_FLOATS,
    _VOCAB_IDX,
)


def format_action_block(
    actions: Iterable[float],
    n_buildings: int,
    socs: Iterable[float] | None = None,
) -> str:
    """Format float actions as the response body (no-ops relabelled IDLE when ``socs`` is given)."""
    actions = list(actions)[:n_buildings]
    if socs is None:
        tokens = [action_to_token(a) for a in actions]
    else:
        socs = list(socs)[:n_buildings]
        tokens = [action_to_token(a, soc=s) for a, s in zip(actions, socs)]
    while len(tokens) < n_buildings:
        tokens.append("IDLE")
    return "\n".join(
        f"<action building={i}>{tok}</action>"
        for i, tok in enumerate(tokens)
    )


# ── Dataset filtering ─────────────────────────────────────────────────────

_SOC_RE = re.compile(r"SoC=\s*([\d.]+)%")


def parse_current_socs(prompt: str) -> list[float]:
    """Parse per-building SoC fractions from the ``Buildings:`` block of a prompt."""
    body = prompt.rsplit("Buildings:", 1)[-1]
    return [float(x) / 100.0 for x in _SOC_RE.findall(body)]


def filter_uninformative_rows(
    rows: list[dict],
    soc_eps: float = 0.02,
    act_eps: float = 0.05,
) -> list[dict]:
    """Drop rows where every building's action is a physical no-op or near zero.

    A cell is a no-op when SoC ≤ soc_eps and action < -act_eps, SoC ≥ 1 - soc_eps and
    action > act_eps, or |action| < act_eps. act_eps (0.05) keeps rows of weak chosen idles.
    Rows whose SoC cannot be parsed are kept.
    """
    kept: list[dict] = []
    for row in rows:
        socs = parse_current_socs(row.get("prompt", ""))
        acts = row.get("actions_float", [])
        if not socs or len(socs) != len(acts):
            kept.append(row)
            continue

        noop = 0
        for soc, a in zip(socs, acts):
            a = float(a)
            if abs(a) < act_eps:
                noop += 1
            elif soc <= soc_eps and a < 0:
                noop += 1
            elif soc >= 1.0 - soc_eps and a > 0:
                noop += 1
        if noop < len(socs):
            kept.append(row)
    return kept


# ── Per-cell supervision masking (physical no-ops) ────────────────────────

def supervision_mask(row: dict) -> list[bool]:
    """Per-building flags: True = a teacher decision, False = a physical no-op.

    Used by the validation metrics and nb 03's report, not by the training loss.
    All True when SoC cannot be parsed.
    """
    socs = parse_current_socs(row.get("prompt", ""))
    acts = row.get("actions_float", [])
    if not acts or len(socs) != len(acts):
        return [True] * len(acts)
    mask: list[bool] = []
    for soc, a in zip(socs, acts):
        a = float(a)
        is_noop = action_to_token(a) != action_to_token(a, soc=soc)
        mask.append(not is_noop)
    return mask


# ── Trajectory dumper ─────────────────────────────────────────────────────

def dump_sac_trajectory_jsonl(
    env,
    agent,
    out_path: str | Path,
    snapshot_fn,
    n_buildings: int | None = None,
    include_meta: bool = True,
    building_slices: list[list[int]] | None = None,
    seed: int | None = None,
    relabel_noops: bool = True,
    q_scorer: Any | None = None,
) -> dict[str, Any]:
    """Run SAC deterministically for one episode and write a JSONL SFT dataset.

    Args:
        building_slices: one row per slice per step (e.g. ``[[0,1,2], [3,4,5]]``); SAC
            still acts on the full env.
        relabel_noops: write physical no-ops as IDLE (raw float kept in actions_float).
        q_scorer: ``q_scorer(full_obs, building_idx, ACTION_VOCAB_FLOATS) -> list[float]``;
            adds ``q`` and ``q_label_idx`` fields. The scorer is make_sac_q_scorer in nb 03.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_env = len(env.buildings)
    if building_slices is None:
        slices = [list(range(n_env))]
    else:
        slices = [list(s) for s in building_slices]
        widths = {len(s) for s in slices}
        if len(widths) != 1:
            raise ValueError(
                f"All building_slices must have the same width; got widths={widths}"
            )

    slice_width = len(slices[0])
    n_b = n_buildings if n_buildings is not None else slice_width
    if n_b != slice_width:
        raise ValueError(
            f"n_buildings={n_b} must equal slice width ({slice_width}); "
            f"pass building_slices with the desired per-row width instead."
        )

    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    done, t = False, 0
    n_steps = 0
    n_rows  = 0
    n_relabeled = 0

    def _emit(f, snap_full, acts_full, reward_full, q_full=None) -> int:
        """Write one row per slice; return the number of no-op relabels."""
        nonlocal n_rows
        relabeled = 0
        for sl_idx, sl in enumerate(slices):
            snap_sl = [snap_full[i] for i in sl]
            acts_sl = [acts_full[i] for i in sl]
            socs_sl = [float(d.get("electrical_storage_soc", 0.0))
                       for d in snap_sl]
            state_text = render_state(snap_sl)
            if relabel_noops:
                relabeled += sum(
                    action_to_token(a) != action_to_token(a, soc=s)
                    for a, s in zip(acts_sl, socs_sl)
                )
            response = format_action_block(
                acts_sl, n_b, socs=socs_sl if relabel_noops else None
            )
            row: dict[str, Any] = {
                "prompt":   f"STATE:\n{state_text}",
                "response": response,
            }
            if include_meta:
                row["t"]             = t
                row["slice"]         = sl
                row["actions_float"] = acts_sl
                row["reward"]        = [reward_full[i] for i in sl]
            if q_full is not None:
                # Critic scores for this row's buildings, and the index of the supervised token.
                label_toks = [
                    action_to_token(a, soc=s) if relabel_noops
                    else action_to_token(a)
                    for a, s in zip(acts_sl, socs_sl)
                ]
                row["q"]           = [list(q_full[i]) for i in sl]
                row["q_label_idx"] = [_VOCAB_IDX[tok] for tok in label_toks]
            f.write(json.dumps(row) + "\n")
            n_rows += 1
        return relabeled

    with open(out_path, "w") as f:
        while not done:
            cur_obs     = obs                                     # pre-step obs
            snap        = snapshot_fn(env)
            actions     = agent.predict(cur_obs, deterministic=True)  # list-of-list
            # SAC returns one [a] per building (active_actions=1).
            acts_flat   = [float(a[0]) if hasattr(a, "__len__") else float(a)
                           for a in actions]
            # Score candidates on the pre-step obs, once per global building.
            q_full = None
            if q_scorer is not None:
                q_full = [
                    [float(v) for v in q_scorer(cur_obs, i, ACTION_VOCAB_FLOATS)]
                    for i in range(n_env)
                ]

            obs, reward, terminated, truncated, _ = env.step(actions)
            reward_flat = [float(r) for r in reward]

            n_relabeled += _emit(f, snap, acts_flat, reward_flat, q_full)

            n_steps += 1
            done = bool(terminated or truncated)
            t   += 1

    return {
        "n_steps":     n_steps,
        "n_rows":      n_rows,
        "path":        str(out_path),
        "n_buildings": n_b,
        "n_slices":    len(slices),
        "n_relabeled": n_relabeled,
    }


# ── Action-token response regex (used by the weighted-CE example) ─────────

_RESPONSE_TOKEN_PER_B_RE = re.compile(r"<action building=(\d+)>([A-Z_0-9]+)</action>")
# Offline CoT rationale (DOTALL: may span newlines); supervised at cot_weight.
_THOUGHT_SPAN_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)


# ════════════════════════════════════════════════════════════════════════════
#  Class-balanced, decision-only SFT loss
# ════════════════════════════════════════════════════════════════════════════
# Loss on action tokens only, weighted by capped inverse class frequency;
# the trainer owns the reduction (make_weighted_ce_trainer_cls).


def action_class_counts(rows: list[dict]) -> dict[str, int]:
    """Count realised response action tokens per class across distillation rows."""
    counts: dict[str, int] = {tok: 0 for tok in ACTION_VOCAB}
    for row in rows:
        for _b, tok in _RESPONSE_TOKEN_PER_B_RE.findall(row.get("response", "")):
            if tok in counts:
                counts[tok] += 1
    return counts


def class_balanced_weights(
    counts: dict[str, int],
    alpha: float = 0.5,
    max_ratio: float = 6.0,
    normalize: bool = True,
) -> dict[str, float]:
    """Capped power-law inverse-frequency class weights.

    ``w_c ∝ (1 / freq_c) ** alpha``, clipped to ``max_ratio`` × the smallest weight,
    optionally rescaled to unit frequency-weighted mean. alpha=0 is plain CE.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if max_ratio < 1.0:
        raise ValueError(f"max_ratio must be >= 1, got {max_ratio}")
    total = sum(n for n in counts.values() if n > 0) or 1
    raw: dict[str, float] = {}
    for tok, n in counts.items():
        if n <= 0:
            continue
        freq = n / total
        raw[tok] = (1.0 / freq) ** alpha
    if not raw:
        return {}
    lo = min(raw.values())
    cap = lo * max_ratio
    raw = {t: min(w, cap) for t, w in raw.items()}
    if normalize:
        mean_w = sum((counts[t] / total) * w for t, w in raw.items())
        if mean_w > 0:
            raw = {t: w / mean_w for t, w in raw.items()}
    return raw


def build_weighted_action_example(
    text: str,
    tokenizer,
    class_weights: dict[str, float],
    max_len: int,
    default_weight: float = 1.0,
    cot_weight: float = 1.0,
    supervise_actions: bool = True,
    supervise_terminator: bool = False,
) -> dict | None:
    """Tokenise one chat ``text``; labels and weights only on action tokens.

    Args:
        tokenizer: a fast tokenizer (needs ``offset_mapping``).
        cot_weight: weight of the ``<thought>`` span; 0 leaves it unsupervised.
        supervise_actions: False masks the action tokens (thought-only rows).
        supervise_terminator: also supervise the token after each action token; needed
            at 21 tokens, where CHARGE_10 is a digit prefix of CHARGE_100.

    Returns:
        ``{"input_ids", "attention_mask", "labels", "weight"}``, or None if no action
        span survives truncation.
    """
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    enc = text_tok(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
    )
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    n = len(ids)
    labels = [-100] * n
    weight = [0.0] * n

    any_supervised = False
    if supervise_actions:
        for m in _RESPONSE_TOKEN_PER_B_RE.finditer(text):
            tok = m.group(2)
            cs, ce = m.start(2), m.end(2)          # char span of the action token
            w = float(class_weights.get(tok, default_weight))
            for i, (a, b) in enumerate(offs):
                # token i overlaps the action-token char span [cs, ce)
                if b > a and a < ce and b > cs:
                    labels[i] = ids[i]
                    weight[i] = w
                    any_supervised = True
                elif supervise_terminator and b > a and a <= ce < b:
                    labels[i] = ids[i]   # the token that closes the action
                    weight[i] = w
    # CoT rows: also supervise the <thought>…</thought> span at cot_weight.
    if cot_weight > 0.0:
        for m in _THOUGHT_SPAN_RE.finditer(text):
            cs, ce = m.start(), m.end()
            w = float(cot_weight)
            for i, (a, b) in enumerate(offs):
                if b > a and a < ce and b > cs:
                    labels[i] = ids[i]
                    weight[i] = w
                    any_supervised = True
    if not any_supervised:
        return None
    return {
        "input_ids":      ids,
        "attention_mask": [1] * n,
        "labels":         labels,
        "weight":         weight,
    }


def make_weighted_ce_collator(tokenizer):
    """Padding collator for the weighted decision-only dataset."""
    import torch
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    pad_id = text_tok.pad_token_id
    if pad_id is None:
        pad_id = text_tok.eos_token_id

    def _collate(features: list[dict]) -> dict:
        maxlen = max(len(f["input_ids"]) for f in features)
        out = {"input_ids": [], "attention_mask": [], "labels": [], "weight": []}
        for f in features:
            pad = maxlen - len(f["input_ids"])
            out["input_ids"].append(f["input_ids"] + [pad_id] * pad)
            out["attention_mask"].append(f["attention_mask"] + [0] * pad)
            out["labels"].append(f["labels"] + [-100] * pad)
            out["weight"].append(f["weight"] + [0.0] * pad)
        return {
            "input_ids":      torch.tensor(out["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(out["attention_mask"], dtype=torch.long),
            "labels":         torch.tensor(out["labels"], dtype=torch.long),
            "weight":         torch.tensor(out["weight"], dtype=torch.float32),
        }
    return _collate


def weighted_ce_loss(logits: "torch.Tensor", labels: "torch.Tensor", weight: "torch.Tensor") -> "torch.Tensor":
    """Class-weighted, decision-only causal-LM loss.

    ``loss = Σ_t w_t · CE(logit_{t-1}, label_t) / Σ_t w_t`` over positions with label ≠ -100.
    """
    import torch
    import torch.nn.functional as F
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weight = weight[:, 1:].contiguous()
    V = shift_logits.size(-1)
    ce = F.cross_entropy(
        shift_logits.view(-1, V).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )                                              # (B*(T-1),)
    w = shift_weight.view(-1)
    w = torch.where(shift_labels.view(-1) == -100, torch.zeros_like(w), w)
    denom = w.sum().clamp_min(1e-8)
    return (ce * w).sum() / denom


def make_weighted_ce_trainer_cls():
    """Build a ``transformers.Trainer`` subclass that computes weighted_ce_loss."""
    from transformers import Trainer

    class WeightedCETrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            weight = inputs.pop("weight")
            labels = inputs.pop("labels")
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            loss = weighted_ce_loss(outputs.logits, labels, weight)
            return (loss, outputs) if return_outputs else loss

    return WeightedCETrainer


# ── Time-contiguous train/val split ───────────────────────────────────

def split_train_val_periodic(
    rows: list[dict],
    val_frac: float = 0.05,
    n_blocks: int = 12,
) -> tuple[list[dict], list[dict]]:
    """Hold out the tail ``val_frac`` of each of ``n_blocks`` contiguous time blocks (all seasons).
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
    sorted_rows = sorted(
        rows,
        key=lambda r: (r.get("t", 0), tuple(r.get("slice", []))),
    )
    n = len(sorted_rows)
    train: list[dict] = []
    val:   list[dict] = []
    for b in range(n_blocks):
        lo, hi = (b * n) // n_blocks, ((b + 1) * n) // n_blocks
        block = sorted_rows[lo:hi]
        if not block:
            continue
        n_val = max(1, int(len(block) * val_frac))
        train.extend(block[:-n_val])
        val.extend(block[-n_val:])
    return train, val


# ── Action-MSE validation ─────────────────────────────────────────────

def action_mse_on_val(
    model,
    tokenizer,
    val_rows: list[dict],
    system_prompt: str,
    n_buildings: int,
    max_new_tokens: int = 90,
    is_gemma: bool = True,
) -> dict[str, Any]:
    """Greedy-decode the SFT model on held-out rows and score it against the teacher's floats.

    No-op cells (supervision_mask) are skipped; unparseable completions are excluded
    from the metrics and counted in ``fallback_rate``. Returns action_mae, action_rmse,
    direction_acc, fallback_rate, class_recall, pred_top_share, pred_entropy and the
    magnitude diagnostics.
    """
    import torch
    from unsloth import FastModel

    FastModel.for_inference(model)
    model.eval()
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    device = next(model.parameters()).device

    preds: list[float] = []
    trues: list[float] = []
    pred_tokens: list[str] = []
    true_tokens: list[str] = []
    fallbacks = 0

    for row in val_rows:
        prompt   = row["prompt"]
        true_acts = list(row.get("actions_float", []))[:n_buildings]
        if len(true_acts) < n_buildings:
            continue
        sup = supervision_mask(row)[:n_buildings]
        if len(sup) < n_buildings or not any(sup):
            continue

        if is_gemma:
            msgs = [{"role": "user",
                     "content": f"{system_prompt}\n\n{prompt}"}]
        else:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ]
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        enc = text_tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=text_tok.eos_token_id,
            )
        completion = text_tok.decode(
            out[0, enc["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        if not any(ACTION_RE.finditer(completion)):
            # Unparseable: counted as a fallback, excluded from the metrics.
            fallbacks += 1
            continue
        pred_acts = parse_actions(completion, n_buildings)

        for b, (p, t) in enumerate(zip(pred_acts, true_acts)):
            if not sup[b]:
                continue
            preds.append(float(p))
            trues.append(float(t))
            pred_tokens.append(action_to_token(float(p)))
            true_tokens.append(action_to_token(float(t)))

    if not preds:
        return {
            "action_mae":     float("nan"),
            "action_rmse":    float("nan"),
            "direction_acc":  float("nan"),
            "fallback_rate":  1.0,
            "class_recall":   {},
            "pred_top_share": 1.0,   # nothing decoded → treat as fully collapsed
            "pred_entropy":   0.0,
            "n_val_rows":     0,
        }

    p_arr = np.asarray(preds, dtype=np.float32)
    t_arr = np.asarray(trues, dtype=np.float32)
    mae   = float(np.abs(p_arr - t_arr).mean())
    rmse  = float(np.sqrt(((p_arr - t_arr) ** 2).mean()))
    # Magnitude: mean |pred| vs |target|, share of |a| >= 0.6.
    pred_abs_mean    = float(np.abs(p_arr).mean())
    target_abs_mean  = float(np.abs(t_arr).mean())
    pred_extreme_frac = float((np.abs(p_arr) >= 0.55).mean())

    # |a| < IDLE_THRESHOLD counts as IDLE.
    def _sign(x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x) < IDLE_THRESHOLD, 0, np.sign(x))
    direction_acc = float((_sign(p_arr) == _sign(t_arr)).mean())

    class_recall: dict[str, float] = {}
    for tok in ACTION_VOCAB:
        idx_true = [i for i, t in enumerate(true_tokens) if t == tok]
        if idx_true:
            correct = sum(1 for i in idx_true if pred_tokens[i] == tok)
            class_recall[tok] = correct / len(idx_true)

    # Prediction health: top-token share and entropy (bits).
    pred_counts: dict[str, int] = {}
    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1
    n_pred = max(1, len(pred_tokens))
    pred_top_share = max(pred_counts.values()) / n_pred
    pred_entropy = float(-sum((c / n_pred) * np.log2(c / n_pred)
                              for c in pred_counts.values()))

    return {
        "action_mae":     mae,
        "action_rmse":    rmse,
        "direction_acc":  direction_acc,
        "fallback_rate":  fallbacks / max(1, len(val_rows)),
        "class_recall":   class_recall,
        "pred_top_share": float(pred_top_share),
        "pred_entropy":   pred_entropy,
        "pred_abs_mean":     pred_abs_mean,
        "target_abs_mean":   target_abs_mean,
        "pred_extreme_frac": pred_extreme_frac,
        "n_val_rows":     len(val_rows),
    }


# ── Early-stop callback factory ───────────────────────────────────────────
# torch / transformers are imported at call time, so the module imports without them.

def make_action_mse_callback_cls():
    """Build an ``ActionMSECallback`` (``TrainerCallback``) class.

    Every ``eval_every_steps`` it scores the held-out rows. Early stop: MAE patience,
    or entropy below ``entropy_floor``. ``best_step``: best direction accuracy among
    non-collapsed, parseable evals (a logged diagnostic; the probe picks the checkpoint).
    The callback calls FastModel.for_inference and restores train mode.
    """
    from transformers import TrainerCallback
    from unsloth import FastModel

    class ActionMSECallback(TrainerCallback):
        """Validation callback; see make_action_mse_callback_cls."""
        def __init__(
            self,
            tokenizer,
            val_rows: list[dict],
            system_prompt: str,
            n_buildings: int,
            eval_every_steps: int = 100,
            patience: int = 3,
            min_delta: float = 1e-3,
            max_new_tokens: int = 90,
            val_sample_n: int | None = 50,
            is_gemma: bool = True,
            min_step: int = 50,
            collapse_gate: float = 0.85,
            max_fallback: float = 0.5,
            entropy_floor: float = 1.5,
            collapse_patience: int = 2,
        ) -> None:
            self.tokenizer        = tokenizer
            self.val_rows         = val_rows
            self.system_prompt    = system_prompt
            self.n_buildings      = n_buildings
            self.eval_every_steps = int(eval_every_steps)
            self.patience         = int(patience)
            self.min_delta        = float(min_delta)
            self.max_new_tokens   = int(max_new_tokens)
            self.val_sample_n     = val_sample_n
            self.is_gemma         = is_gemma
            self.min_step         = int(min_step)
            self.collapse_gate    = float(collapse_gate)
            self.max_fallback     = float(max_fallback)
            self.entropy_floor    = float(entropy_floor)
            self.collapse_patience = int(collapse_patience)
            self.collapse_no_improve = 0
            self.best_mae         = float("inf")
            self.best_mae_step    = -1
            self.no_improve       = 0
            self.best_step        = -1
            self.best_dir_acc     = -1.0
            self.best_top_share   = 1.0
            self.best_sel_mae     = float("nan")
            self.best_sel_entropy = float("nan")
            self.history: list[dict] = []

        def _val_subset(self) -> list[dict]:
            if self.val_sample_n is None or self.val_sample_n >= len(self.val_rows):
                return self.val_rows
            # Deterministic stride subsample: every eval scores the same cells.
            stride = max(1, len(self.val_rows) // self.val_sample_n)
            return self.val_rows[::stride][:self.val_sample_n]

        def on_step_end(self, args, state, control, model=None, **kwargs):
            step = state.global_step
            if step <= 0 or step < self.min_step:
                return control
            if step % self.eval_every_steps != 0:
                return control
            if model is None:
                return control

            metrics = action_mse_on_val(
                model           = model,
                tokenizer       = self.tokenizer,
                val_rows        = self._val_subset(),
                system_prompt   = self.system_prompt,
                n_buildings     = self.n_buildings,
                max_new_tokens  = self.max_new_tokens,
                is_gemma        = self.is_gemma,
            )
            metrics["step"] = step
            self.history.append(metrics)

            mae       = metrics["action_mae"]
            dir_acc   = metrics["direction_acc"]
            top_share = metrics["pred_top_share"]
            entropy   = metrics["pred_entropy"]
            fb        = metrics["fallback_rate"]
            print(
                f"[val] step={step:>5d}  "
                f"mae={mae:.4f}  dir_acc={dir_acc:.3f}  "
                f"top_share={top_share:.3f}  H={entropy:.2f}b  "
                f"fb={fb:.3f}  "
                f"|pred|={metrics['pred_abs_mean']:.3f} vs |tgt|={metrics['target_abs_mean']:.3f} "
                f"extr={metrics['pred_extreme_frac']*100:.0f}%  "
                f"(sel dir={self.best_dir_acc:.3f}@{self.best_step} | "
                f"mae-stop {self.best_mae:.4f}@{self.best_mae_step})"
            )

            valid = (top_share < self.collapse_gate
                     and entropy >= self.entropy_floor
                     and fb <= self.max_fallback
                     and dir_acc == dir_acc)        # not NaN
            better = (dir_acc > self.best_dir_acc + 1e-6
                      or (abs(dir_acc - self.best_dir_acc) <= 1e-6
                          and mae < self.best_sel_mae))
            if valid and better:
                self.best_step        = step
                self.best_dir_acc     = dir_acc
                self.best_top_share   = top_share
                self.best_sel_mae     = mae
                self.best_sel_entropy = entropy

            # Stop on collapse: entropy below the floor for collapse_patience evals.
            if entropy < self.entropy_floor:
                self.collapse_no_improve += 1
                if self.collapse_no_improve >= self.collapse_patience:
                    print(
                        f"[val] early stop: predicted-entropy < "
                        f"{self.entropy_floor:.2f}b for {self.collapse_patience} "
                        f"evals (collapse onset; H={entropy:.2f}b, "
                        f"top_share={top_share:.3f}). Publishing entropy-OK "
                        f"dir-best step {self.best_step} "
                        f"(dir={self.best_dir_acc:.3f}, H={self.best_sel_entropy:.2f}b)."
                    )
                    control.should_training_stop = True
                    FastModel.for_training(model)
                    model.train()
                    return control
            else:
                self.collapse_no_improve = 0

            # Stop on MAE patience.
            if (self.best_mae - mae) > self.min_delta:
                self.best_mae      = mae
                self.best_mae_step = step
                self.no_improve    = 0
            else:
                self.no_improve += 1
                if self.no_improve >= self.patience:
                    print(
                        f"[val] early stop: no val-MAE improvement for "
                        f"{self.patience} evals  (mae-min {self.best_mae:.4f}"
                        f"@{self.best_mae_step}; publishing dir-acc-best "
                        f"step {self.best_step})"
                    )
                    control.should_training_stop = True

            # for_inference left the model in eval mode.
            FastModel.for_training(model)
            model.train()
            return control

    return ActionMSECallback

