"""Typed forensics capability descriptor, backend adapter protocol, and lazy pipeline adapter.

Establishes a single stdlib-only introspection boundary between forensics tools
(`xray.py`, `model_atlas.py`, `reverse_lens.py`, `prompt_probe.py`,
`model_forensics.py`, and UI guards in `magic_mirror.py`) and all model backends
(`NativeLocalPipelineFacade`, `ExternalPipelineFacade`, `HostedPipelineFacade`,
and Hugging Face `diffusers` pipelines).

PyTorch introspection helpers and `DiffusersForensicsAdapter` live in
`forensics_diffusers_adapter.py` so importing this module never loads PyTorch.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch
    from PIL import Image


class UnsupportedForensicsCapabilityError(RuntimeError):
    """Raised when a backend does not support a requested forensics capability."""

    def __init__(
        self,
        capability: str,
        backend: str,
        message: str | None = None,
    ) -> None:
        self.capability = capability
        self.backend = backend
        if message:
            full_msg = message
        else:
            full_msg = f"{backend} does not support forensics capability '{capability}'."
        super().__init__(full_msg)


@dataclass
class CrossAttnLayerInfo:
    index: int
    name: str
    module: Any  # torch.nn.Module
    to_q: Any  # torch.nn.Linear | None
    to_k: Any  # torch.nn.Linear
    to_v: Any  # torch.nn.Linear
    to_k_path: str
    to_v_path: str
    num_heads: int
    head_dim: int
    in_features: int
    out_features: int


@dataclass(frozen=True)
class ForensicsCapabilities:
    """Explicit capability flags and latent geometry metadata for a loaded backend."""

    supports_weight_inspection: bool = False
    supports_text_encoding: bool = False
    supports_vocab_embeddings: bool = False
    supports_native_snippets: bool = False
    supports_concept_batch: bool = False
    is_video: bool = False
    is_hosted: bool = False
    latent_channels: int = 0
    latent_downsample: int = 8
    backend_name: str = ""
    unavailable_reason: str = ""


_CAPABILITY_ATTR_MAP: dict[str, tuple[str, str]] = {
    "weight_inspection": ("supports_weight_inspection", "local weight inspection"),
    "text_encoding": ("supports_text_encoding", "text encoding"),
    "vocab_embeddings": ("supports_vocab_embeddings", "raw vocabulary embeddings"),
    "native_snippets": ("supports_native_snippets", "native snippet rendering"),
    "concept_batch": ("supports_concept_batch", "batched concept encoding"),
}


@runtime_checkable
class ForensicsBackendAdapter(Protocol):
    """Typed introspection and micro-rendering protocol implemented by backend adapters."""

    def capabilities(self) -> ForensicsCapabilities: ...

    def get_device(self) -> torch.device | None: ...

    def get_denoiser(self) -> torch.nn.Module | None: ...

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]: ...

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]: ...

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]: ...

    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]: ...

    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]: ...

    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]: ...

    def encode_probe_phrases(
        self,
        texts: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]: ...

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None: ...

    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]: ...


def require_capability(
    adapter: ForensicsBackendAdapter,
    capability: str,
    *,
    feature: str | None = None,
) -> ForensicsCapabilities:
    """Validate that `adapter` supports `capability` or raise `UnsupportedForensicsCapabilityError`."""
    caps = adapter.capabilities()
    if capability not in _CAPABILITY_ATTR_MAP:
        raise ValueError(f"Unknown forensics capability: {capability!r}")
    attr_name, label = _CAPABILITY_ATTR_MAP[capability]
    if getattr(caps, attr_name, False):
        return caps

    backend = caps.backend_name or adapter.__class__.__name__
    prefix = f"{feature}: " if feature else ""
    if caps.unavailable_reason:
        msg = f"{prefix}{caps.unavailable_reason}"
    elif caps.is_hosted:
        msg = (
            f"{prefix}{backend} does not support {label} because it runs remotely without local weights. "
            "Download a free local model via '⬇ Get Models' to inspect its weights."
        )
    else:
        msg = f"{prefix}{backend} does not support {label}."
    raise UnsupportedForensicsCapabilityError(capability, backend, msg)


def adapt_pipeline(pipe: Any) -> ForensicsBackendAdapter:
    """Return `pipe` as a `ForensicsBackendAdapter` (native/external/hosted facades implement it directly; diffusers pipelines are wrapped)."""
    from forensics_diffusers_adapter import adapt_pipeline as _adapt_pipeline

    return _adapt_pipeline(pipe)


_MOVED_ADAPTER_EXPORTS = frozenset(
    {
        "DiffusersForensicsAdapter",
        "align_tokens_to_seq_len",
        "discover_cross_attn_layers_from_module",
        "extract_raw_vocab_from_encoder",
        "extract_tokens_batch_from_tokenizer",
        "extract_tokens_from_tokenizer",
    }
)


def __getattr__(name: str) -> Any:
    if name in _MOVED_ADAPTER_EXPORTS:
        import forensics_diffusers_adapter

        return getattr(forensics_diffusers_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CrossAttnLayerInfo",
    "ForensicsBackendAdapter",
    "ForensicsCapabilities",
    "UnsupportedForensicsCapabilityError",
    "adapt_pipeline",
    "require_capability",
]
