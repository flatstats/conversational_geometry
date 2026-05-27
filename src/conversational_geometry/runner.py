from __future__ import annotations

import json
import math
import string
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ExperimentConfig:
    model_name: str
    conversation_path: Path
    output_dir: Path
    injection_text: str
    injection_interval_tokens: int = 128
    max_new_tokens_per_turn: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    do_sample: bool = True
    device: str = "auto"
    dtype: str = "auto"
    capture_layers: tuple[int, ...] | None = None
    save_full_vectors: bool = False
    save_attention_summaries: bool = False
    attention_summary_top_k: int = 3
    attention_recent_window: int = 32
    seed: int = 7
    reset_prev_vectors_each_turn: bool = False
    single_injection_total_tokens: int | None = None
    single_injection_after_turn: int | None = None
    disable_injection: bool = False
    prompt_format: str = "auto"


def load_conversation(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and "user_turns" in payload:
        return {
            "initial_messages": (
                [{"role": "system", "content": payload["system_prompt"]}]
                if payload.get("system_prompt")
                else []
            ),
            "turns": [
                {
                    "user": turn["content"],
                    "turn": turn.get("turn"),
                    "assistant": turn.get("assistant"),
                }
                for turn in payload["user_turns"]
            ],
            "experiment_meta": {
                "experiment": payload.get("experiment"),
                "model": payload.get("model"),
                "conditions": payload.get("conditions", {}),
                "injection_prompt": payload.get("injection_prompt"),
                "injection_after_turn": payload.get("injection_after_turn"),
            },
        }
    if isinstance(payload, list):
        return {
            "initial_messages": payload[:-1],
            "turns": [{"user": payload[-1]["content"]}] if payload else [],
        }
    if not isinstance(payload, dict):
        raise ValueError("Conversation file must be a JSON object or a list of chat messages.")
    payload.setdefault("initial_messages", [])
    payload.setdefault("turns", [])
    return payload


def validate_conversation(payload: dict[str, Any]) -> None:
    for message in payload["initial_messages"]:
        if "role" not in message or "content" not in message:
            raise ValueError("Each initial message must include 'role' and 'content'.")
    for turn in payload["turns"]:
        if "user" not in turn:
            raise ValueError("Each turn must include a 'user' field.")


def resolve_dtype(dtype: str) -> torch.dtype | str:
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


def resolve_prompt_format(tokenizer: AutoTokenizer, prompt_format: str) -> str:
    if prompt_format not in {"auto", "chat", "plain"}:
        raise ValueError(f"Unsupported prompt format: {prompt_format}")
    if prompt_format == "auto":
        return "chat" if tokenizer.chat_template else "plain"
    if prompt_format == "chat" and not tokenizer.chat_template:
        raise ValueError(
            "Cannot use --prompt-format chat because tokenizer.chat_template is not set. "
            "Use --prompt-format plain for base models."
        )
    return prompt_format


def encode_messages(
    *,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    prompt_format: str,
) -> dict[str, torch.Tensor]:
    resolved_format = resolve_prompt_format(tokenizer, prompt_format)
    if resolved_format == "chat":
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            return_tensors="pt",
            return_dict=True,
        )

    prompt = render_plain_prompt(messages, add_generation_prompt=add_generation_prompt)
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded.pop("token_type_ids", None)
    return encoded


def render_plain_prompt(messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower()
        content = str(message.get("content", ""))
        label = {
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
        }.get(role, role.title() or "Message")
        parts.append(f"{label}: {content}".rstrip())

    if add_generation_prompt and (not messages or messages[-1].get("role") != "assistant"):
        parts.append("Assistant:")
    return "\n\n".join(parts)


class HiddenStateExperiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._previous_vectors: dict[int, np.ndarray] = {}
        self._global_step = 0
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        torch_dtype = resolve_dtype(config.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.prompt_format = resolve_prompt_format(self.tokenizer, config.prompt_format)
        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": config.device,
        }
        if config.save_attention_summaries:
            model_kwargs["attn_implementation"] = "eager"
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)
        self.model.eval()

    def run(self) -> dict[str, Any]:
        scenario = load_conversation(self.config.conversation_path)
        validate_conversation(scenario)
        messages = [dict(message) for message in scenario["initial_messages"]]
        traces: list[dict[str, Any]] = []
        injections: list[dict[str, Any]] = []
        turns_summary: list[dict[str, Any]] = []
        global_generated_tokens = 0
        reminder_injected = False
        last_generation_trace: dict[str, Any] | None = None

        for turn_index, turn in enumerate(scenario["turns"]):
            if self.config.reset_prev_vectors_each_turn:
                self._previous_vectors.clear()
            if (
                not self.config.disable_injection
                and self.config.injection_text
                and not reminder_injected
                and self.config.single_injection_after_turn is not None
                and (turn_index + 1) == (self.config.single_injection_after_turn + 1)
            ):
                messages.append({"role": "system", "content": self.config.injection_text})
                post_trace = self._snapshot_context(
                    messages=messages,
                    turn_index=turn_index,
                    injection_index=1,
                    event="post_injection_reencode",
                )
                traces.append(post_trace)
                injections.append(
                    {
                        "turn_index": turn_index,
                        "user_text": turn["user"],
                        "injection_index": 1,
                        "injected_before_turn": turn_index + 1,
                        "global_generated_tokens_before_injection": global_generated_tokens,
                        "generated_tokens_before_injection": None,
                        "injection_text": self.config.injection_text,
                        "before_trace_ref": last_generation_trace["trace_id"] if last_generation_trace else None,
                        "after_trace_ref": post_trace["trace_id"],
                        "jump_metrics": (
                            self._summarize_injection_jump(last_generation_trace, post_trace)
                            if last_generation_trace is not None
                            else {}
                        ),
                    }
                )
                reminder_injected = True
            messages.append({"role": "user", "content": turn["user"]})
            if turn.get("assistant") is not None:
                turn_result = self._run_scripted_turn(
                    messages=messages,
                    turn_index=turn_index,
                    user_text=turn["user"],
                    turn_config=turn,
                    reminder_injected=reminder_injected,
                )
            else:
                turn_result = self._run_turn(
                    messages=messages,
                    turn_index=turn_index,
                    user_text=turn["user"],
                    turn_config=turn,
                    global_generated_tokens=global_generated_tokens,
                    reminder_injected=reminder_injected,
                )
            traces.extend(turn_result["traces"])
            injections.extend(turn_result["injections"])
            turns_summary.append(turn_result["turn_summary"])
            messages.append({"role": "assistant", "content": turn_result["assistant_text"]})
            global_generated_tokens += turn_result["generated_tokens"]
            reminder_injected = turn_result["reminder_injected"]
            last_generation_trace = turn_result["last_generation_trace"]

        summary = {
            "model_name": self.config.model_name,
            "conversation_path": str(self.config.conversation_path),
            "output_dir": str(self.config.output_dir),
            "default_injection_interval_tokens": self.config.injection_interval_tokens,
            "default_injection_text": self.config.injection_text,
            "max_new_tokens_per_turn": self.config.max_new_tokens_per_turn,
            "num_turns": len(turns_summary),
            "num_injections": len(injections),
            "single_injection_total_tokens": self.config.single_injection_total_tokens,
            "single_injection_after_turn": self.config.single_injection_after_turn,
            "prompt_format": self.prompt_format,
            "capture_layers": list(self._capture_layers()),
            "save_attention_summaries": self.config.save_attention_summaries,
            "attention_summary_top_k": self.config.attention_summary_top_k,
            "attention_recent_window": self.config.attention_recent_window,
            "turns": turns_summary,
            "final_messages": messages,
        }
        self._write_json("summary.json", summary)
        self._write_json("injections.json", injections)
        self._write_jsonl("traces.jsonl", traces)
        return summary

    def _run_scripted_turn(
        self,
        messages: list[dict[str, str]],
        turn_index: int,
        user_text: str,
        turn_config: dict[str, Any],
        reminder_injected: bool,
    ) -> dict[str, Any]:
        assistant_text = str(turn_config["assistant"])
        turn_summary = {
            "turn_index": turn_index,
            "user_text": user_text,
            "assistant_text": assistant_text,
            "generated_tokens": 0,
            "num_injections": 0,
            "injection_interval_tokens": int(
                turn_config.get("injection_interval_tokens", self.config.injection_interval_tokens)
            ),
            "max_new_tokens": int(turn_config.get("max_new_tokens", self.config.max_new_tokens_per_turn)),
            "reminder_injected": reminder_injected,
            "scripted_assistant": True,
        }
        return {
            "assistant_text": assistant_text,
            "generated_tokens": 0,
            "traces": [],
            "injections": [],
            "turn_summary": turn_summary,
            "reminder_injected": reminder_injected,
            "last_generation_trace": None,
        }

    def _run_turn(
        self,
        messages: list[dict[str, str]],
        turn_index: int,
        user_text: str,
        turn_config: dict[str, Any],
        global_generated_tokens: int,
        reminder_injected: bool,
    ) -> dict[str, Any]:
        assistant_text = ""
        traces: list[dict[str, Any]] = []
        injections: list[dict[str, Any]] = []
        generated_token_ids: list[int] = []
        injection_count = 0
        turn_injection_text = turn_config.get("injection_text", self.config.injection_text)
        turn_injection_interval = int(
            turn_config.get("injection_interval_tokens", self.config.injection_interval_tokens)
        )
        turn_max_new_tokens = int(turn_config.get("max_new_tokens", self.config.max_new_tokens_per_turn))
        single_injection_mode = (
            (
                self.config.single_injection_total_tokens is not None
                or self.config.single_injection_after_turn is not None
            )
            and not self.config.disable_injection
            and bool(self.config.injection_text)
        )
        next_injection_at = (
            None
            if self.config.disable_injection or single_injection_mode or not turn_injection_text
            else turn_injection_interval if turn_injection_interval > 0 else None
        )
        past_key_values = None
        attention_mask = None
        input_ids = None
        turn_messages = [dict(message) for message in messages]
        last_generation_trace: dict[str, Any] | None = None

        while len(generated_token_ids) < turn_max_new_tokens:
            if input_ids is None:
                encoded = self._encode_messages(self._assembled_messages(turn_messages, assistant_text))
                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                    output_attentions=self.config.save_attention_summaries,
                    return_dict=True,
                )

            logits = outputs.logits[:, -1, :]
            next_token_id = self._sample_next_token(logits)
            token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)
            trace_entry = self._trace_entry(
                turn_index=turn_index,
                turn_token_index=len(generated_token_ids),
                token_id=next_token_id,
                token_text=token_text,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                input_ids=input_ids,
                event="generation",
                injection_index=injection_count,
            )
            traces.append(trace_entry)
            last_generation_trace = trace_entry

            generated_token_ids.append(next_token_id)
            assistant_text = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)

            if next_token_id == self.tokenizer.eos_token_id:
                break

            should_inject = False
            if (
                self.config.single_injection_total_tokens is not None
                and not self.config.disable_injection
                and self.config.injection_text
                and not reminder_injected
            ):
                should_inject = (
                    global_generated_tokens + len(generated_token_ids)
                    >= self.config.single_injection_total_tokens
                )
            elif next_injection_at is not None and len(generated_token_ids) == next_injection_at and len(generated_token_ids) < turn_max_new_tokens:
                should_inject = True

            if should_inject and len(generated_token_ids) < turn_max_new_tokens:
                injection_count += 1
                before_trace = trace_entry
                turn_messages.append({"role": "system", "content": turn_injection_text})
                encoded = self._encode_messages(self._assembled_messages(turn_messages, assistant_text))
                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]
                past_key_values = None

                with torch.no_grad():
                    post_outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                        output_hidden_states=True,
                        output_attentions=self.config.save_attention_summaries,
                        return_dict=True,
                    )
                post_trace = self._trace_entry(
                    turn_index=turn_index,
                    turn_token_index=len(generated_token_ids),
                    token_id=None,
                    token_text="",
                    hidden_states=post_outputs.hidden_states,
                    attentions=post_outputs.attentions,
                    input_ids=input_ids,
                    event="post_injection_reencode",
                    injection_index=injection_count,
                )
                traces.append(post_trace)
                injection_metrics = self._summarize_injection_jump(before_trace, post_trace)
                injections.append(
                    {
                        "turn_index": turn_index,
                        "user_text": user_text,
                        "injection_index": injection_count,
                        "global_generated_tokens_before_injection": global_generated_tokens + len(generated_token_ids),
                        "generated_tokens_before_injection": len(generated_token_ids),
                        "injection_text": turn_injection_text,
                        "before_trace_ref": before_trace["trace_id"],
                        "after_trace_ref": post_trace["trace_id"],
                        "jump_metrics": injection_metrics,
                    }
                )
                if single_injection_mode:
                    reminder_injected = True
                    next_injection_at = None
                else:
                    next_injection_at += turn_injection_interval
                input_ids = input_ids[:, -1:]
                past_key_values = post_outputs.past_key_values
                continue

            input_ids = torch.tensor([[next_token_id]], device=logits.device)
            attention_mask = self._append_attention_mask(attention_mask, logits.device)
            past_key_values = outputs.past_key_values

        turn_summary = {
            "turn_index": turn_index,
            "user_text": user_text,
            "assistant_text": assistant_text,
            "generated_tokens": len(generated_token_ids),
            "num_injections": len(injections),
            "injection_interval_tokens": turn_injection_interval,
            "max_new_tokens": turn_max_new_tokens,
            "reminder_injected": reminder_injected,
        }
        return {
            "assistant_text": assistant_text,
            "traces": traces,
            "injections": injections,
            "turn_summary": turn_summary,
            "generated_tokens": len(generated_token_ids),
            "reminder_injected": reminder_injected,
            "last_generation_trace": last_generation_trace,
        }

    def _assembled_messages(
        self,
        messages: list[dict[str, str]],
        assistant_text: str,
    ) -> list[dict[str, str]]:
        assembled = [dict(message) for message in messages]
        if assistant_text:
            assembled.append({"role": "assistant", "content": assistant_text})
        return assembled

    def _encode_messages(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        encoded = encode_messages(
            tokenizer=self.tokenizer,
            messages=messages,
            add_generation_prompt=True,
            prompt_format=self.prompt_format,
        )
        return {key: value.to(self.model.device) for key, value in encoded.items()}

    def _encode_messages_no_generation_prompt(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        encoded = encode_messages(
            tokenizer=self.tokenizer,
            messages=messages,
            add_generation_prompt=False,
            prompt_format=self.prompt_format,
        )
        return {key: value.to(self.model.device) for key, value in encoded.items()}

    def _sample_next_token(self, logits: torch.Tensor) -> int:
        if not self.config.do_sample:
            return int(torch.argmax(logits, dim=-1).item())
        temperature = max(self.config.temperature, 1e-5)
        probs = torch.softmax(logits / temperature, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cumulative_probs > self.config.top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        token_id = sorted_indices.gather(-1, sampled)
        return int(token_id.item())

    def _capture_layers(self) -> tuple[int, ...]:
        if self.config.capture_layers is not None:
            return self.config.capture_layers
        num_layers = self.model.config.num_hidden_layers
        mid = num_layers // 2
        return (0, mid, num_layers - 1)

    def _trace_entry(
        self,
        turn_index: int,
        turn_token_index: int,
        token_id: int | None,
        token_text: str,
        hidden_states: tuple[torch.Tensor, ...],
        attentions: tuple[torch.Tensor, ...] | None,
        input_ids: torch.Tensor,
        event: str,
        injection_index: int,
    ) -> dict[str, Any]:
        layer_metrics: dict[str, Any] = {}
        for layer_idx in self._capture_layers():
            vector = hidden_states[layer_idx + 1][0, -1, :].detach().float().cpu().numpy()
            previous_vector = self._previous_vectors.get(layer_idx)
            metrics: dict[str, Any] = {
                "l2_norm": float(np.linalg.norm(vector)),
                "mean": float(vector.mean()),
                "std": float(vector.std()),
                "min": float(vector.min()),
                "max": float(vector.max()),
            }
            if previous_vector is not None:
                metrics["delta_l2"] = float(np.linalg.norm(vector - previous_vector))
                denom = np.linalg.norm(vector) * np.linalg.norm(previous_vector)
                metrics["cosine_to_prev"] = float(np.dot(vector, previous_vector) / denom) if denom else math.nan
            if self.config.save_full_vectors:
                metrics["vector"] = vector.tolist()
            layer_metrics[str(layer_idx)] = metrics
            self._previous_vectors[layer_idx] = vector

        attention_metrics = self._attention_trace_entry(attentions=attentions, input_ids=input_ids)

        trace = {
            "trace_id": f"{event}_turn{turn_index}_inj{injection_index}_step{turn_token_index}",
            "global_step": self._global_step,
            "turn_index": turn_index,
            "turn_token_index": turn_token_index,
            "token_id": token_id,
            "token_text": token_text,
            "event": event,
            "injection_index": injection_index,
            "layer_metrics": layer_metrics,
        }
        if attention_metrics:
            trace["attention_metrics"] = attention_metrics
        self._global_step += 1
        return trace

    def _snapshot_context(
        self,
        messages: list[dict[str, str]],
        turn_index: int,
        injection_index: int,
        event: str,
    ) -> dict[str, Any]:
        encoded = self._encode_messages_no_generation_prompt(messages)
        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                use_cache=False,
                output_hidden_states=True,
                output_attentions=self.config.save_attention_summaries,
                return_dict=True,
            )
        return self._trace_entry(
            turn_index=turn_index,
            turn_token_index=-1,
            token_id=None,
            token_text="",
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            input_ids=encoded["input_ids"],
            event=event,
            injection_index=injection_index,
        )

    def _summarize_injection_jump(
        self,
        before_trace: dict[str, Any],
        after_trace: dict[str, Any],
    ) -> dict[str, dict[str, float]]:
        jump_metrics: dict[str, dict[str, float]] = {}
        for layer_idx in before_trace["layer_metrics"]:
            before_metrics = before_trace["layer_metrics"][layer_idx]
            after_metrics = after_trace["layer_metrics"][layer_idx]
            jump_metrics[layer_idx] = {
                "norm_delta_across_injection": after_metrics["l2_norm"] - before_metrics["l2_norm"],
                "trajectory_jump_delta_l2": after_metrics.get("delta_l2", math.nan),
                "trajectory_jump_cosine_to_prev": after_metrics.get("cosine_to_prev", math.nan),
            }
        return jump_metrics

    def _attention_trace_entry(
        self,
        *,
        attentions: tuple[torch.Tensor, ...] | None,
        input_ids: torch.Tensor,
    ) -> dict[str, Any]:
        if not self.config.save_attention_summaries or attentions is None:
            return {}

        input_token_ids = input_ids[0].detach().cpu().tolist()
        suffix_token_texts = [
            self.tokenizer.decode([token_id], skip_special_tokens=False)
            for token_id in input_token_ids
        ]
        attention_metrics: dict[str, Any] = {}

        for layer_idx in self._capture_layers():
            if layer_idx >= len(attentions):
                continue
            layer_attention = attentions[layer_idx][0, :, -1, :].detach().float().cpu().numpy()
            total_positions = int(layer_attention.shape[-1])
            known_suffix_len = len(suffix_token_texts)
            prefix_len = max(0, total_positions - known_suffix_len)
            token_texts = ["<past_context>"] * prefix_len + suffix_token_texts[-total_positions:]
            punctuation_mask = np.asarray(
                ([False] * prefix_len)
                + [self._is_punctuation_token(text) for text in suffix_token_texts[-total_positions:]],
                dtype=bool,
            )
            head_metrics: dict[str, Any] = {}
            for head_idx, head_attention in enumerate(layer_attention):
                head_sum = float(head_attention.sum())
                if head_sum <= 0.0:
                    continue
                normalized = head_attention / head_sum
                entropy = float(-(normalized * np.log(np.clip(normalized, 1e-12, 1.0))).sum())
                max_entropy = math.log(len(normalized)) if len(normalized) > 1 else 0.0
                argmax_position = int(np.argmax(normalized))
                recent_window = min(max(1, int(self.config.attention_recent_window)), len(normalized))
                top_k = min(max(1, int(self.config.attention_summary_top_k)), len(normalized))
                top_positions = np.argsort(normalized)[-top_k:][::-1]
                head_metrics[str(head_idx)] = {
                    "attention_entropy": entropy,
                    "attention_entropy_normalized": (entropy / max_entropy) if max_entropy > 0 else 0.0,
                    "max_attention": float(normalized[argmax_position]),
                    "argmax_position": argmax_position,
                    "argmax_distance_from_end": int(len(normalized) - 1 - argmax_position),
                    "recent_window": recent_window,
                    "recent_attention_mass": float(normalized[-recent_window:].sum()),
                    "punctuation_attention_mass": float(normalized[punctuation_mask].sum()) if punctuation_mask.any() else 0.0,
                    "top_positions": [int(position) for position in top_positions.tolist()],
                    "top_tokens": [token_texts[int(position)] for position in top_positions.tolist()],
                    "top_token_weights": [float(normalized[int(position)]) for position in top_positions.tolist()],
                }
            if head_metrics:
                attention_metrics[str(layer_idx)] = head_metrics
        return attention_metrics

    def _is_punctuation_token(self, token_text: str) -> bool:
        stripped = token_text.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", "")
        if not stripped:
            return False
        return all(
            character in string.punctuation or unicodedata.category(character).startswith("P")
            for character in stripped
        )

    def _append_attention_mask(self, attention_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        new_mask = torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device)
        return torch.cat([attention_mask.to(device), new_mask], dim=1)

    def _write_json(self, name: str, payload: Any) -> None:
        path = self.output_dir / name
        path.write_text(json.dumps(payload, indent=2))

    def _write_jsonl(self, name: str, rows: list[dict[str, Any]]) -> None:
        path = self.output_dir / name
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


def parse_capture_layers(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    return values or None
