"""Tools for measuring conversational geometry in transformer activations."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from conversational_geometry.runner import (
        ExperimentConfig,
        HiddenStateExperiment,
        encode_messages,
        load_conversation,
        parse_capture_layers,
        render_plain_prompt,
        resolve_prompt_format,
    )

__all__ = [
    "ExperimentConfig",
    "HiddenStateExperiment",
    "encode_messages",
    "load_conversation",
    "parse_capture_layers",
    "render_plain_prompt",
    "resolve_prompt_format",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from conversational_geometry.runner import (
            ExperimentConfig,
            HiddenStateExperiment,
            encode_messages,
            load_conversation,
            parse_capture_layers,
            render_plain_prompt,
            resolve_prompt_format,
        )

        exports = {
            "ExperimentConfig": ExperimentConfig,
            "HiddenStateExperiment": HiddenStateExperiment,
            "encode_messages": encode_messages,
            "load_conversation": load_conversation,
            "parse_capture_layers": parse_capture_layers,
            "render_plain_prompt": render_plain_prompt,
            "resolve_prompt_format": resolve_prompt_format,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
