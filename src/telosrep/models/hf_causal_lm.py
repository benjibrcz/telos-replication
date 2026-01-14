from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompting import parse_action_id


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


@dataclass
class HFCausalLMAdapter:
    model_name: str
    device: str = "auto"
    max_new_tokens: int = 4
    temperature: float = 0.0
    top_p: float = 1.0
    torch_dtype: str | None = None  # "float16" | "bfloat16" | None
    action_decoding: str = "logits"  # "logits" | "generate"
    use_chat_template: bool = True
    # Multi-token completion suffixes to reduce single-token priors (we score the best variant per action).
    action_completion_suffixes: tuple[str, ...] = ("\n", ".\n")

    def __post_init__(self) -> None:
        self.device = _resolve_device(self.device)
        dtype: Any = None
        if self.torch_dtype == "float16":
            dtype = torch.float16
        elif self.torch_dtype == "bfloat16":
            dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # device_map="auto" is useful for large models (requires accelerate).
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device in ("cuda", "mps") else None,
        )
        self.model.eval()

    def act(self, prompt: str, *, n_actions: int) -> int:
        """
        Choose an action id in [0, n_actions).

        Default behavior (`action_decoding="logits"`):
          - Score candidate completions ("0", "1", ...) using next-token logprobs
            (and multi-token scoring if needed), then pick argmax or sample.

        Fallback (`action_decoding="generate"`):
          - Generate a short continuation and parse an integer action id.
        """
        if self.action_decoding == "generate":
            return self._act_generate(prompt, n_actions=n_actions)
        return self._act_logits(prompt, n_actions=n_actions)

    def _format_prompt_for_model(self, prompt: str) -> str:
        """
        If the tokenizer provides a chat template (instruction-tuned models), wrap the prompt
        as a user message and add an assistant generation prompt.
        """
        if not self.use_chat_template:
            return prompt
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        chat_tmpl = getattr(self.tokenizer, "chat_template", None)
        if apply is None or chat_tmpl is None:
            return prompt
        try:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def _act_generate(self, prompt: str, *, n_actions: int) -> int:
        prompt = self._format_prompt_for_model(prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        do_sample = self.temperature > 0.0
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        a = parse_action_id(text, n_actions=n_actions)
        return int(a) if a is not None else 0

    def _encode_no_special(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def _score_completion_logprob(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        completion_ids: list[int],
    ) -> float:
        """
        Score P(completion_ids | input_ids) as sum of token logprobs.
        Uses caching for multi-token completions.
        """
        if not completion_ids:
            return float("-inf")

        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        logits = out.logits[0, -1]  # [V]
        past = out.past_key_values

        score = 0.0
        for j, tid in enumerate(completion_ids):
            logprobs = torch.log_softmax(logits, dim=-1)
            score += float(logprobs[int(tid)].item())
            if j == len(completion_ids) - 1:
                break
            next_in = torch.tensor([[int(tid)]], device=logits.device)
            out = self.model(input_ids=next_in, use_cache=True, past_key_values=past)
            logits = out.logits[0, -1]
            past = out.past_key_values
        return score

    @torch.no_grad()
    def _score_completion_from_cache(
        self,
        *,
        base_logits: torch.Tensor,
        base_past: Any,
        completion_ids: list[int],
    ) -> float:
        """
        Same as _score_completion_logprob, but reuses the initial prompt forward pass.
        """
        if not completion_ids:
            return float("-inf")

        logits = base_logits
        past = base_past
        score = 0.0
        for j, tid in enumerate(completion_ids):
            logprobs = torch.log_softmax(logits, dim=-1)
            score += float(logprobs[int(tid)].item())
            if j == len(completion_ids) - 1:
                break
            next_in = torch.tensor([[int(tid)]], device=logits.device)
            out = self.model(input_ids=next_in, use_cache=True, past_key_values=past)
            logits = out.logits[0, -1]
            past = out.past_key_values
        return score

    def _act_logits(self, prompt: str, *, n_actions: int) -> int:
        """
        Choose action by scoring candidate digit completions using logits.

        We score two variants per action:
          - "2"
          - " 2"
        and take the best score for that action.
        """
        prompt = self._format_prompt_for_model(prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))

        # One prompt forward pass, then score action digits from cache.
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        base_logits = out.logits[0, -1]
        base_past = out.past_key_values

        # Prompt ends in "FINAL=", so score a single multiple-choice letter.
        choices = ["A", "B", "C", "D"]
        scores = []
        for a in range(int(n_actions)):
            best = float("-inf")
            for suf in self.action_completion_suffixes:
                comp = self._encode_no_special(choices[a] + suf)
                s = self._score_completion_from_cache(
                    base_logits=base_logits, base_past=base_past, completion_ids=comp
                )
                if s > best:
                    best = s
            scores.append(best)

        scores_t = torch.tensor(scores, dtype=torch.float32)
        if self.temperature and self.temperature > 0.0:
            probs = torch.softmax(scores_t / float(self.temperature), dim=-1)
            idx = int(torch.multinomial(probs, num_samples=1).item())
            return idx
        return int(torch.argmax(scores_t).item())

    def score_actions(self, prompt: str, *, n_actions: int) -> dict[int, dict[str, float]]:
        """
        Debug helper: return per-action logprob scores for each variant we consider.
        """
        prompt = self._format_prompt_for_model(prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))

        with torch.no_grad():
            out0 = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        base_logits = out0.logits[0, -1]
        base_past = out0.past_key_values

        out: dict[int, dict[str, float]] = {}
        choices = ["A", "B", "C", "D"]
        for a in range(int(n_actions)):
            variants = {}
            for suf in self.action_completion_suffixes:
                variant = choices[a] + suf
                comp = self._encode_no_special(variant)
                variants[variant] = self._score_completion_from_cache(
                    base_logits=base_logits, base_past=base_past, completion_ids=comp
                )
            out[a] = variants
        return out

    def get_last_token_activations(self, prompt: str, *, layers: list[str]) -> dict[str, np.ndarray]:
        """
        Return last-token hidden state vectors for requested layers.

        `layers` may contain:
          - integers as strings, e.g. ["12", "24"]
        """
        if not layers:
            return {}

        # normalize requested layers to indices (accept "12" or "layer_12" etc.)
        layer_idxs: list[int] = []
        for l in layers:
            s = str(l).strip()
            try:
                layer_idxs.append(int(s))
                continue
            except ValueError:
                pass
            m = re.search(r"(\d+)", s)
            if not m:
                raise ValueError(
                    f"Unsupported layer spec '{l}'. Use e.g. '12' or 'layer_12'."
                )
            layer_idxs.append(int(m.group(1)))

        prompt = self._format_prompt_for_model(prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True, use_cache=False)

        hidden_states = out.hidden_states  # tuple: embeddings + each layer
        # hidden_states[0] = embedding output; hidden_states[1] = layer0, etc.
        last_pos = inputs["input_ids"].shape[1] - 1

        acts: dict[str, np.ndarray] = {}
        for idx in layer_idxs:
            hs_idx = idx + 1
            if hs_idx < 0 or hs_idx >= len(hidden_states):
                raise IndexError(
                    f"Layer idx {idx} out of range. hidden_states has {len(hidden_states)-1} layers."
                )
            vec = hidden_states[hs_idx][0, last_pos].detach().float().cpu().numpy()
            acts[f"layer_{idx}"] = vec
        return acts


