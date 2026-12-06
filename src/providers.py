"""LLM provider: LocalHFProvider, a local HuggingFace causal LM with batched greedy decoding."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, Callable

from src.agent import (
    ACTION_RE,
    make_prompt,
    parse_actions,
)


_logger = logging.getLogger(__name__)


def _parse_or_fallback(
    raw: str, n_buildings: int
) -> tuple[list[float], str, bool]:
    """Turn a raw model response into `(actions, raw, used_fallback)`."""
    if ACTION_RE.search(raw):
        return parse_actions(raw, n_buildings), raw, False
    return [0.0] * n_buildings, raw, True


# ──────────────────────────────────────────────────────────────────────────────
#  Local HuggingFace provider
# ──────────────────────────────────────────────────────────────────────────────

class LocalHFProvider:
    """Local HuggingFace causal LM provider.

    Either auto-loads ``model_id`` from the Hub, or wraps a pre-loaded ``model`` +
    ``tokenizer`` (e.g. Unsloth/PEFT); ``model_id`` still selects the gemma/qwen3 handling.

    Args:
        prompt_builder: ``n_buildings -> system prompt``; default ``make_prompt(n, cot=True)``.
            Use the prompt the adapter was trained with.
        disable_adapter: run generation with the PEFT adapter bypassed (base model in place).
    """

    def __init__(
        self,
        model_id: str | None = None,
        *,
        model: "Any" = None,
        tokenizer: "Any" = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 250,
        prompt_builder: Callable[[int], str] | None = None,
        disable_adapter: bool = False,
        label: str | None = None,
    ):
        import torch

        if (model is None) != (tokenizer is None):
            raise ValueError("Pass model and tokenizer together, or neither.")
        if model is None and model_id is None:
            raise ValueError("Provide model_id (auto-load) or (model, tokenizer).")

        self.max_new_tokens  = max_new_tokens
        self.prompt_builder  = prompt_builder or (lambda n: make_prompt(n, cot=True))
        self.disable_adapter = disable_adapter
        self.name            = "local_hf"

        if model is not None:
            self.model     = model
            self.tokenizer = tokenizer
            self.model_id  = model_id or getattr(model, "name_or_path", "loaded_model")
            self._device   = next(model.parameters()).device
        else:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.model_id = model_id
            self._device  = "cuda" if torch.cuda.is_available() else "cpu"

            print(f"Loading {model_id} on {self._device} …")
            _compute_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            load_kw: dict = {"device_map": "auto"}
            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=_compute_dtype,
                )
            else:
                load_kw["torch_dtype"] = (
                    _compute_dtype if self._device == "cuda" else torch.float32
                )

            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            n_params = sum(p.numel() for p in self.model.parameters()) / 1e9
            mem_gb   = torch.cuda.memory_allocated() / 1e9 if self._device == "cuda" else 0.0
            print(f"  ✓ {n_params:.2f}B params | GPU mem: {mem_gb:.1f} GB")

        self.model.eval()
        self._is_qwen3 = "qwen3" in str(self.model_id).lower()
        self._is_gemma = "gemma"  in str(self.model_id).lower()
        # Disable Qwen3's thinking mode for control output.
        self._chat_kw = {"enable_thinking": False} if self._is_qwen3 else {}

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Fallback chat template if the tokenizer has none.
        if getattr(self.tokenizer, "chat_template", None) is None:
            self.tokenizer.chat_template = (
                "{% for message in messages %}"
                "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
                "{% endfor %}"
                "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
            )

        suffix = str(self.model_id).split('/')[-1]
        adapter_tag = " (base)" if disable_adapter else ""
        self.label = label or f"local:{suffix}{adapter_tag}"

        if self._is_qwen3:
            print("  Qwen3 detected — thinking mode disabled (enable_thinking=False)")
        if self._is_gemma:
            print("  Gemma detected — system prompt merged into user message")
        if disable_adapter:
            print("  disable_adapter=True — every forward bypasses the LoRA")

    # ── internal generation helpers ─────────────────────────────────────────
    def _build_messages(self, system: str, user: str) -> list[dict]:
        """Chat messages for one turn (Gemma: system prompt folded into the user turn)."""
        if self._is_gemma:
            return [{"role": "user", "content": f"{system}\n\n{user}"}]
        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]

    def _adapter_ctx(self):
        """PEFT context that bypasses the LoRA when ``disable_adapter`` is set, else a no-op."""
        if self.disable_adapter and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return nullcontext()

    def _generate_batch(
        self, messages_list: list[list[dict]], max_new: int
    ) -> list[str]:
        """Greedy-decode a left-padded batch of chat-message lists; return new text per item."""
        import torch

        if not messages_list:
            return []

        id_list: list[torch.Tensor] = []
        for messages in messages_list:
            try:
                enc = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    **self._chat_kw,
                )
                if not isinstance(enc, torch.Tensor):
                    enc = enc["input_ids"]
            except TypeError:
                # Processor tokenizers reject string content with tokenize=True: render to text, then encode (as in training).
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **self._chat_kw,
                )
                text_tok = getattr(self.tokenizer, "tokenizer", self.tokenizer)
                enc = text_tok(
                    text, return_tensors="pt", add_special_tokens=False
                ).input_ids
            id_list.append(enc)

        n      = len(id_list)
        max_p  = max(t.shape[1] for t in id_list)
        pad_id = self.tokenizer.pad_token_id
        input_ids      = torch.full((n, max_p), pad_id, dtype=id_list[0].dtype)
        attention_mask = torch.zeros((n, max_p), dtype=torch.long)
        for i, t in enumerate(id_list):
            length = t.shape[1]
            input_ids[i, max_p - length:]      = t[0]
            attention_mask[i, max_p - length:] = 1
        input_ids      = input_ids.to(self._device)
        attention_mask = attention_mask.to(self._device)

        with torch.no_grad(), self._adapter_ctx():
            output_ids = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
            )

        new_tokens = output_ids[:, max_p:]
        return [
            self.tokenizer.decode(row, skip_special_tokens=True)
            for row in new_tokens
        ]

    def complete_batch(
        self,
        system: str,
        users: list[str],
        max_tokens: int | None = None,
    ) -> list[str]:
        """Generate one continuation for each user prompt in a single call."""
        if not users:
            return []
        max_new = max_tokens or self.max_new_tokens
        return self._generate_batch(
            [self._build_messages(system, u) for u in users], max_new
        )

    def step_batch(
        self,
        state_texts: list[str],
        system: str | None = None,
        n_buildings: int = 6,
        max_tokens: int | None = None,
        **kwargs,
    ) -> list[tuple[list[float], str, bool]]:
        """Batched step: one generation call; returns ``(actions, raw, fallback)`` per state text.

        Unparseable responses fall back to zeros (greedy decoding, so no retry).
        """
        _system = system or self.prompt_builder(n_buildings)
        raws = self.complete_batch(
            _system,
            [f"STATE:\n{s}" for s in state_texts],
            max_tokens=max_tokens,
        )
        results: list[tuple[list[float], str, bool]] = []
        for raw in raws:
            actions, _, used_fallback = _parse_or_fallback(raw, n_buildings)
            if used_fallback:
                _logger.warning(
                    "LocalHF fallback model=%s — returning zeros", self.model_id
                )
            results.append((actions, raw, used_fallback))
        return results
