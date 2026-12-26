"""
Free, zero-signup hosted image generation backends for Magic Mirror.

Provides instant out-of-the-box image generation when a user has no local models
installed, without requiring any account creation or API key:
  - Pollinations.ai (image.pollinations.ai) — keyless public Flux & Turbo endpoints
  - AI Horde (aihorde.net) — community crowdsourced Stable Diffusion / SDXL via
    the official anonymous key ("0000000000")

Network requests are ONLY made when the user explicitly selects and runs a
``hosted:...`` model. Local models remain 100% offline.
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

import requests
from PIL import Image
from requests.adapters import HTTPAdapter

from backend_contracts import BackendCapabilities, build_backend_capabilities
from domain_types import ModelFamily, StreamEventType
from forensics_contract import (
    CrossAttnLayerInfo,
    ForensicsCapabilities,
    UnsupportedForensicsCapabilityError,
)
from logging_utils import log_warning
from model_schema import ModelSpec
from stream_contracts import (
    _UNSET,
    StreamDispatchRequest,
    _resolve_stream_dispatch_request,
)

if TYPE_CHECKING:
    import torch

HOSTED_MODEL_PREFIX = "hosted:"
HOSTED_MAX_WORKERS = 4

POLLINATIONS_IMAGE_BASE = "https://image.pollinations.ai/prompt"
AI_HORDE_API_BASE = "https://aihorde.net/api/v2"
AI_HORDE_ANON_KEY = "0000000000"
AI_HORDE_CLIENT_AGENT = "MagicMirror:0.1:github.com/magic-mirror"

_DEFAULT_REQUESTS_SESSION = requests.Session
_DEFAULT_REQUESTS_GET = requests.get
_DEFAULT_REQUESTS_POST = requests.post
_DEFAULT_REQUESTS_DELETE = requests.delete

HOSTED_MODEL_PRESETS: list[dict[str, Any]] = [
    ModelSpec(
        id="hosted:pollinations:flux",
        name="☁ Free Hosted · Pollinations Flux (No Sign-Up)",
        family=ModelFamily.HOSTED,
        arch="Free Hosted · Pollinations",
        input_kind="text",
        modality="image",
        default_steps=1,
        default_cfg=0.0,
        default_size=768,
        default_width=768,
        default_height=768,
        default_scheduler="default",
        description=(
            "Free community-hosted Flux image generation via Pollinations.ai. "
            "No account or API key required — prompts are sent over HTTPS."
        ),
        extra={
            "short_name": "Pollinations Flux",
            "provider": "pollinations",
            "remote_model": "flux",
            "is_hosted": True,
            "homepage": "https://pollinations.ai/",
        },
    ).to_dict(),
    ModelSpec(
        id="hosted:pollinations:turbo",
        name="☁ Free Hosted · Pollinations Turbo (No Sign-Up)",
        family=ModelFamily.HOSTED,
        arch="Free Hosted · Pollinations",
        input_kind="text",
        modality="image",
        default_steps=1,
        default_cfg=0.0,
        default_size=512,
        default_width=512,
        default_height=512,
        default_scheduler="default",
        description=(
            "Fast, free keyless Turbo image generation via Pollinations.ai. "
            "No sign-up required — great for rapid previews without local GPU weights."
        ),
        extra={
            "short_name": "Pollinations Turbo",
            "provider": "pollinations",
            "remote_model": "turbo",
            "is_hosted": True,
            "homepage": "https://pollinations.ai/",
        },
    ).to_dict(),
    ModelSpec(
        id="hosted:aihorde:auto",
        name="☁ Free Hosted · AI Horde Community (No Sign-Up)",
        family=ModelFamily.HOSTED,
        arch="Free Hosted · AI Horde",
        input_kind="text",
        modality="image",
        default_steps=24,
        default_cfg=7.0,
        default_size=512,
        default_width=512,
        default_height=512,
        default_scheduler="default",
        description=(
            "Volunteer-powered Stable Diffusion network using the anonymous key "
            "(no sign-up). Supports negative prompts, steps, and CFG; queue wait times vary."
        ),
        extra={
            "short_name": "AI Horde Community",
            "provider": "aihorde",
            "remote_model": "auto",
            "is_hosted": True,
            "homepage": "https://aihorde.net/",
        },
    ).to_dict(),
]

_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in HOSTED_MODEL_PRESETS}


def is_hosted_model_id(model_id: str | None) -> bool:
    return bool(model_id and str(model_id).strip().startswith(HOSTED_MODEL_PREFIX))


def is_hosted_status(status: dict[str, Any] | None) -> bool:
    """Return True when an engine status dictionary represents a remote hosted model."""
    if not isinstance(status, dict):
        return False
    caps = status.get("capabilities")
    if isinstance(caps, dict) and "is_hosted" in caps:
        return bool(caps.get("is_hosted"))
    return is_hosted_model_id(str(status.get("model_id") or ""))


def get_hosted_preset(model_id: str) -> dict[str, Any] | None:
    return _PRESET_MAP.get(str(model_id or "").strip())


class HostedPipelineFacade:
    """Lightweight pipeline facade representing a free remote no-signup image provider."""

    def __init__(self, preset: dict[str, Any]) -> None:
        self.preset = dict(preset)
        self.model_id: str = str(preset["id"])
        self.short_name: str = str(preset.get("short_name") or preset["name"])
        self.provider: str = str(preset["provider"])
        self.remote_model: str = str(preset.get("remote_model") or "flux")
        self.is_hosted: bool = True
        self.is_video_model: bool = False
        self.transformer = None
        self.unet = None
        self.vae = None
        self.tokenizer = None

    def capabilities(self) -> ForensicsCapabilities:
        return ForensicsCapabilities(
            supports_weight_inspection=False,
            supports_text_encoding=False,
            supports_vocab_embeddings=False,
            supports_native_snippets=False,
            supports_concept_batch=False,
            is_video=False,
            is_hosted=True,
            latent_channels=0,
            latent_downsample=0,
            backend_name="HostedPipelineFacade",
            unavailable_reason=(
                f"{self.short_name} is a remote hosted model without local weights or text encoder. "
                "Download a free local model via '⬇ Get Models' to run forensics and inspection tools."
            ),
        )

    def _fail_unsupported(self, capability: str) -> Any:
        caps = self.capabilities()
        raise UnsupportedForensicsCapabilityError(
            capability,
            caps.backend_name,
            caps.unavailable_reason,
        )

    def get_device(self) -> torch.device | None:
        return None

    def get_denoiser(self) -> torch.nn.Module | None:
        return None

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]:
        return self._fail_unsupported("weight_inspection")

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]:
        words = text.split() or ["<empty>"]
        return words, [True] * len(words)

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]:
        return [self.extract_tokens(t) for t in texts]

    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]:
        return self._fail_unsupported("text_encoding")

    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]:
        return self._fail_unsupported("text_encoding")

    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]:
        return self._fail_unsupported("text_encoding")

    def encode_probe_phrases(
        self,
        texts: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        return self._fail_unsupported("text_encoding")

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None:
        return None

    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        return self._fail_unsupported("native_snippets")

    def unload(self) -> None:
        """No local GPU resources to release for hosted models."""
        return None


def load_hosted_model(
    model_id: str,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[HostedPipelineFacade, BackendCapabilities]:
    """Initialize a HostedPipelineFacade without making network requests until generation."""
    preset = get_hosted_preset(model_id)
    if preset is None:
        known = ", ".join(p["id"] for p in HOSTED_MODEL_PRESETS)
        raise ValueError(f"Unknown hosted model '{model_id}'. Available: {known}")

    facade = HostedPipelineFacade(preset)
    is_horde = facade.provider == "aihorde"
    caps: BackendCapabilities = build_backend_capabilities(
        pipeline_class="HostedPipelineFacade",
        is_dit=False,
        is_video=False,
        is_hosted=True,
        provider=facade.provider,
        remote_model=facade.remote_model,
        short_name=facade.short_name,
        arch=preset.get("arch", "Free Hosted"),
        family=ModelFamily.HOSTED,
        latent_channels=0,
        scheduler_class="Remote",
        is_flow_match=False,
        supports_prompt=True,
        supports_negative_prompt=is_horde,
        supports_class_labels=False,
        supports_image=False,
        native_image=False,
        supports_mask=False,
        native_mask=False,
        supports_control_image=False,
        supports_strength=False,
        supports_weight_inspection=False,
        supports_sculpt=False,
        supports_guidance_scale=is_horde,
        supports_size=True,
        default_size=int(preset.get("default_size", 768)),
        default_frames=1,
        default_fps=16,
        class_count=0,
        class_examples=[],
        call_params=(
            ["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale"]
            if is_horde
            else ["prompt", "width", "height"]
        ),
        cpu_decode_default=False,
    )
    if emit:
        emit({"type": StreamEventType.STATUS, "message": f"Ready — {facade.short_name} (Free Hosted · No Sign-Up)"})
    return facade, caps


def _decode_image_bytes(raw: bytes, provider_label: str) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except Exception as exc:
        raise RuntimeError(
            f"{provider_label} returned an unreadable response instead of an image. "
            "The free service may be temporarily busy — try again in a moment, switch to another "
            "free hosted option, or download a local model via Get Models."
        ) from exc


def _create_hosted_session(pool_size: int) -> requests.Session:
    session = requests.Session()
    size = max(1, int(pool_size))
    if hasattr(session, "mount"):
        adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    return session


def _use_session_transport(session: requests.Session | None, current_fn: Any, default_fn: Any) -> bool:
    if session is None:
        return False
    return current_fn is default_fn or type(session) is not _DEFAULT_REQUESTS_SESSION


def _http_get(session: requests.Session | None, url: str, **kwargs: Any) -> Any:
    if _use_session_transport(session, requests.get, _DEFAULT_REQUESTS_GET):
        assert session is not None
        return session.get(url, **kwargs)
    return requests.get(url, **kwargs)


def _http_post(session: requests.Session | None, url: str, **kwargs: Any) -> Any:
    if _use_session_transport(session, requests.post, _DEFAULT_REQUESTS_POST):
        assert session is not None
        return session.post(url, **kwargs)
    return requests.post(url, **kwargs)


def _http_delete(session: requests.Session | None, url: str, **kwargs: Any) -> Any:
    if _use_session_transport(session, requests.delete, _DEFAULT_REQUESTS_DELETE):
        assert session is not None
        return session.delete(url, **kwargs)
    return requests.delete(url, **kwargs)


class _CompositeCancelEvent:
    """Signals cancellation if either the caller's cancel_event or internal abort_event is set."""

    def __init__(self, external: Any, internal: threading.Event) -> None:
        self._external = external
        self._internal = internal

    def is_set(self) -> bool:
        return self._internal.is_set() or (self._external is not None and self._external.is_set())


def _is_cancelled(cancel_event: Any) -> bool:
    return cancel_event is not None and bool(cancel_event.is_set())


def _generate_pollinations_tile(
    prompt: str,
    *,
    model: str,
    width: int,
    height: int,
    seed: int,
    timeout_s: float = 90.0,
    session: requests.Session | None = None,
) -> Image.Image:
    encoded_prompt = quote(prompt, safe="")
    params = urlencode(
        {
            "width": int(max(256, min(1536, width))),
            "height": int(max(256, min(1536, height))),
            "seed": int(seed),
            "model": model,
            "nologo": "true",
        }
    )
    url = f"{POLLINATIONS_IMAGE_BASE}/{encoded_prompt}?{params}"
    headers = {
        "User-Agent": "MagicMirror/0.1 (+https://github.com/magic-mirror)",
        "Accept": "image/*,*/*;q=0.8",
    }
    try:
        resp = _http_get(session, url, headers=headers, timeout=timeout_s)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Pollinations.ai ({type(exc).__name__}). "
            "Check your internet connection, try AI Horde, or download a local model via Get Models."
        ) from exc

    if resp.status_code in (402, 429):
        raise RuntimeError(
            f"Pollinations.ai free tier is temporarily rate-limited (HTTP {resp.status_code}). "
            "Wait a few seconds, switch to 'AI Horde Community', or download a local model via Get Models."
        )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Pollinations.ai returned HTTP {resp.status_code}. "
            "Try again shortly, switch to 'AI Horde Community', or download a local model via Get Models."
        )
    return _decode_image_bytes(resp.content, "Pollinations.ai")


@dataclass(frozen=True)
class AiHordeTileRequest:
    """Immutable request parameters for generating a single tile via AI Horde."""

    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 24
    cfg: float = 7.0
    seed: int = 0
    cancel_event: Any = None
    emit: Callable[[dict[str, Any]], None] | None = None
    tile_index: int = 0
    batch_size: int = 1
    poll_interval_s: float = 2.0
    max_wait_s: float = 240.0


def _resolve_aihorde_tile_request(
    prompt: str | AiHordeTileRequest,
    *,
    request: AiHordeTileRequest | None,
    negative_prompt: Any,
    width: Any,
    height: Any,
    steps: Any,
    cfg: Any,
    seed: Any,
    cancel_event: Any,
    emit: Any,
    tile_index: Any,
    batch_size: Any,
    poll_interval_s: Any,
    max_wait_s: Any,
) -> AiHordeTileRequest:
    legacy_tail: dict[str, Any] = {
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "cancel_event": cancel_event,
        "emit": emit,
        "tile_index": tile_index,
        "batch_size": batch_size,
        "poll_interval_s": poll_interval_s,
        "max_wait_s": max_wait_s,
    }
    if isinstance(prompt, AiHordeTileRequest):
        if request is not None:
            raise TypeError(
                "_generate_aihorde_tile() received AiHordeTileRequest both positionally and via 'request'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both AiHordeTileRequest and legacy tile argument(s): {', '.join(provided)}"
            )
        return prompt

    if request is not None:
        if not isinstance(request, AiHordeTileRequest):
            raise TypeError(f"request must be an AiHordeTileRequest instance, got {type(request).__name__}")
        all_legacy = {"prompt": prompt, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'request' and legacy tile argument(s): {', '.join(provided)}"
            )
        return request

    required = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "cancel_event": cancel_event,
    }
    missing = [k for k, v in required.items() if v is _UNSET]
    if missing:
        raise TypeError(f"_generate_aihorde_tile() missing required argument(s): {', '.join(missing)}")

    return AiHordeTileRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        cancel_event=cancel_event,
        emit=(None if emit is _UNSET else emit),
        tile_index=(0 if tile_index is _UNSET else tile_index),
        batch_size=(1 if batch_size is _UNSET else batch_size),
        poll_interval_s=(2.0 if poll_interval_s is _UNSET else poll_interval_s),
        max_wait_s=(240.0 if max_wait_s is _UNSET else max_wait_s),
    )


def _generate_aihorde_tile(
    prompt: str | AiHordeTileRequest = _UNSET,
    *,
    request: AiHordeTileRequest | None = None,
    session: requests.Session | None = None,
    negative_prompt: str = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    seed: int = _UNSET,
    cancel_event: Any = _UNSET,
    emit: Callable[[dict[str, Any]], None] | None = _UNSET,
    tile_index: int = _UNSET,
    batch_size: int = _UNSET,
    poll_interval_s: float = _UNSET,
    max_wait_s: float = _UNSET,
) -> Image.Image:
    tile_req = _resolve_aihorde_tile_request(
        prompt,
        request=request,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        cancel_event=cancel_event,
        emit=emit,
        tile_index=tile_index,
        batch_size=batch_size,
        poll_interval_s=poll_interval_s,
        max_wait_s=max_wait_s,
    )
    prompt_str = tile_req.prompt
    negative_prompt = tile_req.negative_prompt
    width = tile_req.width
    height = tile_req.height
    steps = tile_req.steps
    cfg = tile_req.cfg
    seed = tile_req.seed
    cancel_event = tile_req.cancel_event
    emit = tile_req.emit
    tile_index = tile_req.tile_index
    batch_size = tile_req.batch_size
    poll_interval_s = tile_req.poll_interval_s
    max_wait_s = tile_req.max_wait_s

    # AI Horde anonymous requests allow up to 512-1024px (multiples of 64) and <= 50 steps.
    w = max(256, min(1024, (int(width) // 64) * 64 or 512))
    h = max(256, min(1024, (int(height) // 64) * 64 or 512))
    clamped_steps = max(8, min(50, int(steps or 24)))
    clamped_cfg = max(1.0, min(15.0, float(cfg if cfg > 0 else 7.0)))

    full_prompt = prompt_str.strip()
    if negative_prompt.strip():
        full_prompt = f"{full_prompt} ### {negative_prompt.strip()}"

    headers = {
        "apikey": AI_HORDE_ANON_KEY,
        "Content-Type": "application/json",
        "Client-Agent": AI_HORDE_CLIENT_AGENT,
    }
    payload: dict[str, Any] = {
        "prompt": full_prompt,
        "params": {
            "width": w,
            "height": h,
            "steps": clamped_steps,
            "cfg_scale": clamped_cfg,
            "seed": str(int(seed)),
            "n": 1,
        },
        "nsfw": True,
        "censor_nsfw": False,
        "r2": True,
        "shared": False,
    }

    if _is_cancelled(cancel_event):
        raise InterruptedError("Hosted generation cancelled")

    try:
        submit_resp = _http_post(
            session,
            f"{AI_HORDE_API_BASE}/generate/async",
            json=payload,
            headers=headers,
            timeout=30.0,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach AI Horde ({type(exc).__name__}). "
            "Check your internet connection, try Pollinations, or download a local model."
        ) from exc

    if submit_resp.status_code not in (200, 202):
        detail = ""
        try:
            detail = str(submit_resp.json().get("message") or "")
        except Exception:
            detail = submit_resp.text[:160]
        raise RuntimeError(
            f"AI Horde rejected request (HTTP {submit_resp.status_code}: {detail}). "
            "Try smaller resolution (512×512), switch to Pollinations, or download a local model."
        )

    req_id = str(submit_resp.json().get("id") or "")
    if not req_id:
        raise RuntimeError("AI Horde did not return a job ID.")

    t0 = time.monotonic()
    tile_tag = f" ({tile_index + 1}/{batch_size})" if batch_size > 1 else ""
    try:
        while True:
            if _is_cancelled(cancel_event):
                try:
                    _http_delete(
                        session,
                        f"{AI_HORDE_API_BASE}/generate/status/{req_id}",
                        headers=headers,
                        timeout=10.0,
                    )
                except Exception:
                    pass
                raise InterruptedError("Hosted generation cancelled")

            if time.monotonic() - t0 > max_wait_s:
                try:
                    _http_delete(
                        session,
                        f"{AI_HORDE_API_BASE}/generate/status/{req_id}",
                        headers=headers,
                        timeout=10.0,
                    )
                except Exception:
                    pass
                raise RuntimeError(
                    "AI Horde anonymous queue timed out. Try Pollinations.ai for instant generation "
                    "or download a local model via Get Models."
                )

            try:
                chk = _http_get(
                    session,
                    f"{AI_HORDE_API_BASE}/generate/check/{req_id}",
                    headers=headers,
                    timeout=20.0,
                )
                chk.raise_for_status()
                info = chk.json()
            except requests.RequestException as exc:
                raise RuntimeError(f"AI Horde status check failed ({type(exc).__name__}).") from exc

            if info.get("faulted"):
                raise RuntimeError("AI Horde worker faulted on this prompt. Please retry or try Pollinations.")
            if not info.get("is_possible", True):
                raise RuntimeError(
                    "No online AI Horde volunteer workers currently match these settings (try 512×512)."
                )
            if info.get("done"):
                break

            q_pos = info.get("queue_position", 0)
            wait_s = info.get("wait_time", 0)
            if emit:
                msg = (
                    f"AI Horde{tile_tag}: queue #{q_pos} · ~{wait_s}s…"
                    if q_pos
                    else f"AI Horde{tile_tag}: generating on volunteer GPU (~{wait_s}s)…"
                )
                emit({"type": StreamEventType.STATUS, "message": msg})

            sleep_end = time.monotonic() + poll_interval_s
            while time.monotonic() < sleep_end:
                if _is_cancelled(cancel_event):
                    break
                time.sleep(0.15)

        st_resp = _http_get(
            session,
            f"{AI_HORDE_API_BASE}/generate/status/{req_id}",
            headers=headers,
            timeout=30.0,
        )
        st_resp.raise_for_status()
        gens = st_resp.json().get("generations") or []
        if not gens:
            raise RuntimeError("AI Horde finished without returning an image.")

        img_ref = str(gens[0].get("img") or "")
        if img_ref.startswith("http://") or img_ref.startswith("https://"):
            img_resp = _http_get(session, img_ref, timeout=60.0)
            img_resp.raise_for_status()
            return _decode_image_bytes(img_resp.content, "AI Horde")
        raw = base64.b64decode(img_ref)
        return _decode_image_bytes(raw, "AI Horde")
    except InterruptedError:
        raise
    except RuntimeError:
        raise
    except Exception as exc:
        log_warning("aihorde_fetch_failed")
        raise RuntimeError(f"AI Horde download failed: {exc}") from exc


def run_hosted_stream(
    facade: HostedPipelineFacade | StreamDispatchRequest = _UNSET,
    _capabilities: dict[str, Any] = _UNSET,
    req: Any = _UNSET,
    prompts: list[str] = _UNSET,
    _labels: list[str] = _UNSET,
    seeds: list[int] = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    cancel_event: Any = _UNSET,
    emit: Callable[[dict[str, Any]], None] = _UNSET,
    *,
    request: StreamDispatchRequest | None = None,
) -> tuple[list[Image.Image], int]:
    """Generate 1..N grid images via a free no-signup hosted provider and stream tile progress."""
    dispatch = _resolve_stream_dispatch_request(
        "run_hosted_stream",
        facade,
        _capabilities,
        req,
        prompts,
        _labels,
        seeds,
        width,
        height,
        _UNSET,
        _UNSET,
        cancel_event,
        emit,
        request,
        include_input=False,
        include_mask=False,
        caps_name="_capabilities",
        labels_name="_labels",
    )
    hosted_facade: HostedPipelineFacade = dispatch.facade
    req = dispatch.req
    prompts = dispatch.prompts
    seeds = dispatch.seeds
    width = dispatch.width
    height = dispatch.height
    cancel_event = dispatch.cancel_event
    emit = dispatch.emit

    batch_size = len(prompts)
    placeholder = Image.new("RGB", (width, height), (14, 18, 30))
    images: list[Image.Image] = [placeholder.copy() for _ in range(batch_size)]
    if batch_size == 0:
        return images, batch_size

    if hosted_facade.provider not in ("pollinations", "aihorde"):
        raise ValueError(f"Unsupported hosted provider: {hosted_facade.provider}")

    t_start = time.perf_counter()
    emit_lock = threading.Lock()

    def _safe_emit(ev: dict[str, Any]) -> None:
        if emit is not None:
            with emit_lock:
                emit(ev)

    max_workers = 1 if batch_size == 1 else min(batch_size, HOSTED_MAX_WORKERS)
    abort_event = threading.Event()
    effective_cancel = _CompositeCancelEvent(cancel_event, abort_event)

    def _run_tile(idx: int, session: requests.Session) -> tuple[Image.Image, int]:
        if effective_cancel.is_set():
            raise InterruptedError("Hosted generation cancelled")

        tile_prompt = prompts[idx]
        tile_seed = int(seeds[idx])
        tile_t0 = time.perf_counter()

        _safe_emit(
            {
                "type": StreamEventType.STATUS,
                "message": (
                    f"{hosted_facade.short_name}: requesting image {idx + 1}/{batch_size}…"
                    if batch_size > 1
                    else f"{hosted_facade.short_name}: generating remotely…"
                ),
            }
        )

        if hosted_facade.provider == "pollinations":
            img = _generate_pollinations_tile(
                tile_prompt,
                model=hosted_facade.remote_model,
                width=width,
                height=height,
                seed=tile_seed,
                session=session,
            )
        else:
            img = _generate_aihorde_tile(
                AiHordeTileRequest(
                    prompt=tile_prompt,
                    negative_prompt=str(getattr(req, "negative_prompt", "") or ""),
                    width=width,
                    height=height,
                    steps=int(getattr(req, "steps", 24) or 24),
                    cfg=float(getattr(req, "guidance_scale", 7.0) or 7.0),
                    seed=tile_seed,
                    cancel_event=effective_cancel,
                    emit=_safe_emit,
                    tile_index=idx,
                    batch_size=batch_size,
                ),
                session=session,
            )

        return img, int((time.perf_counter() - tile_t0) * 1000)

    session = _create_hosted_session(max_workers)
    try:
        if batch_size == 1:
            if _is_cancelled(cancel_event):
                raise InterruptedError("Hosted generation cancelled")
            img, _tile_ms = _run_tile(0, session)
            if _is_cancelled(cancel_event):
                raise InterruptedError("Hosted generation cancelled")
            images[0] = img
            return images, batch_size

        first_error: BaseException | None = None
        cancelled = False
        completed_count = 0

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="hosted-tile",
        ) as pool:
            future_to_idx: dict[concurrent.futures.Future[tuple[Image.Image, int]], int] = {}
            for idx in range(batch_size):
                if _is_cancelled(cancel_event):
                    cancelled = True
                    abort_event.set()
                    break
                fut = pool.submit(_run_tile, idx, session)
                future_to_idx[fut] = idx

            if cancelled:
                for pending in future_to_idx:
                    pending.cancel()
            else:
                for fut in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        img, tile_ms = fut.result()
                    except (InterruptedError, concurrent.futures.CancelledError):
                        cancelled = True
                        abort_event.set()
                        for pending in future_to_idx:
                            pending.cancel()
                        break
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                        abort_event.set()
                        for pending in future_to_idx:
                            pending.cancel()
                        break

                    if _is_cancelled(cancel_event):
                        cancelled = True
                        abort_event.set()
                        for pending in future_to_idx:
                            pending.cancel()
                        break

                    images[idx] = img
                    completed_count += 1
                    if completed_count < batch_size:
                        _safe_emit(
                            {
                                "type": StreamEventType.STEP,
                                "run_id": req.run_id,
                                "step": completed_count,
                                "total_steps": batch_size,
                                "stage": ModelFamily.HOSTED,
                                "decoder": ModelFamily.HOSTED,
                                "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                                "step_ms": tile_ms,
                                "is_video": False,
                                "pil_images": list(images),
                            }
                        )

        if first_error is not None:
            raise first_error
        if cancelled or _is_cancelled(cancel_event):
            raise InterruptedError("Hosted generation cancelled")
    finally:
        session.close()

    return images, batch_size
